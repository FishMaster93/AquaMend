"""
实验 A：融合方法对比（模块 3 的替代方案）。同一个可用模态专家 h_s^t + 同一个补回分支学生 h_o^t，只换融合方式。
η = 1.0 / 0.9，两个时间表，3 seed。
规则类（无参数）：
  product   : p_s·p_o/π（我们，贝叶斯乘积）
  prod_noprior : p_s·p_o（logit 相加，不除以先验）
  avg       : (p_s + p_o)/2
  maxconf   : 取最大概率更高的那一路
  entropy   : 按 exp(−熵) 加权平均
  ds        : Dempster–Shafer（以归一化熵为不确定质量做折扣后组合）
学习类（需要训练，只能用伪标签或部分真实标签）：
  head_pl   : 融合头（[log p_s, log p_o] → MLP），用修好后数据的伪标签训练（学生用折外预测）
  gate_pl   : 门控融合（逐样本学两路权重），用伪标签训练
  head_lab  : 融合头，用坏时两路完整的有标签样本训练（只在 η < 1 时可行）
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from framework import DEV, N_PHASE, load_all
from common import C
import bench as B
import theory as TH
from s2_missing import schedule
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}
RULES = ['product', 'prod_noprior', 'avg', 'maxconf', 'entropy', 'ds']
LEARN = ['head_pl', 'gate_pl', 'head_lab']


def acc(p, y):
    return 100 * (p.argmax(1) == y).float().mean().item()


def ent(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1) / np.log(C)


def rule_fuse(ps, po, pi, kind):
    if kind == 'product':
        return ps * po / pi[None]
    if kind == 'prod_noprior':
        return ps * po
    if kind == 'avg':
        return (ps + po) / 2
    if kind == 'maxconf':
        use_s = (ps.max(1).values >= po.max(1).values)[:, None]
        return torch.where(use_s, ps, po)
    if kind == 'entropy':
        ws, wo = torch.exp(-ent(ps))[:, None], torch.exp(-ent(po))[:, None]
        return (ws * ps + wo * po) / (ws + wo)
    if kind == 'ds':
        us, uo = ent(ps)[:, None], ent(po)[:, None]
        ms, mo = (1 - us) * ps, (1 - uo) * po
        return ms * mo + ms * uo + us * mo
    raise ValueError(kind)


class Head(nn.Module):
    def __init__(self, gate=False):
        super().__init__()
        self.gate = gate
        self.net = nn.Sequential(nn.Linear(2 * C, 32), nn.ReLU(), nn.Linear(32, 1 if gate else C))

    def forward(self, ls, lo):
        x = torch.cat([ls, lo], 1)
        if self.gate:
            g = torch.sigmoid(self.net(x))
            return g * ls + (1 - g) * lo
        return self.net(x)


def train_head(gate, ls, lo, y, g, epochs=200):
    h = Head(gate).to(DEV)
    opt = torch.optim.Adam(h.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        loss = F.cross_entropy(h(ls, lo), y)
        opt.zero_grad(); loss.backward(); opt.step()
    h.eval()
    return h


def run_species(model, norm, g, data, task, sched, k, seed, args):
    s, o = sched[k], OTHER[sched[k]]
    t = task[k]
    keep = t['m'][:, 0 if s == 'a' else 1]
    dep = B.pool(task, k, 1.0, seed, norm)
    va, te = data[k]['val'], data[k]['test']
    pi = torch.bincount(t['y'], minlength=C).float()
    pi = pi / pi.sum()
    full = t['m'].all(1)
    xl, yl = (norm(o, t[o][full]), t['y'][full]) if full.any() else (None, None)
    expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                norm(s, t[s][keep]), t['y'][keep])
    with torch.no_grad():
        zs_val, zs_U, zs_te = expert(norm(s, va[s])), expert(dep[s]), expert(norm(s, te[s]))
    tau = TH.fit_temperature_nll(zs_val, va['y'])
    yh = zs_U.argmax(1)
    cf = TH.CrossFit(model, o, dep[o], yh, torch.eye(C, device=DEV), args, g, x_lab=xl, y_lab=yl)
    with torch.no_grad():
        zo_te = cf.predict(norm(o, te[o]))
    ps, po = (zs_te / tau).softmax(1), zo_te.softmax(1)
    out = {'expert_only': acc(ps, te['y'])}
    for r in RULES:
        out[r] = acc(rule_fuse(ps, po, pi, r), te['y'])
    lsU, loU = (zs_U / tau).log_softmax(1), cf.oof.log_softmax(1)
    lsT, loT = (zs_te / tau).log_softmax(1), zo_te.log_softmax(1)
    for nm, gate in [('head_pl', False), ('gate_pl', True)]:
        h = train_head(gate, lsU, loU, yh, g)
        with torch.no_grad():
            out[nm] = acc(h(lsT, loT), te['y'])
    if full.sum() >= 20:
        with torch.no_grad():
            ls_l = (expert(norm(s, t[s][full])) / tau).log_softmax(1)
            lo_l = cf.predict(norm(o, t[o][full])).log_softmax(1)
        h = train_head(False, ls_l, lo_l, t['y'][full], g)
        with torch.no_grad():
            out['head_lab'] = acc(h(lsT, loT), te['y'])
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.9')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'fusion_compare.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop')
    data = load_all()
    res = json.load(open(a0.out)) if os.path.exists(a0.out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                key = f'{sc}/eta{eta:g}/{seed}'
                if key in res:
                    continue
                sched = schedule(sc, seed)
                task = B.make_task(data, sched, eta, 0.5, seed)
                model, mem, norm, g = TH.build_shared(data, task, seed, args)
                res[key] = {'sched': sched, 'per': {k: run_species(model, norm, g, data, task, sched, k, seed, args)
                                                    for k in range(N_PHASE) if sched[k] != 'av'}}
                json.dump(res, open(a0.out, 'w'), indent=1)
                torch.cuda.empty_cache()
                print(f'done {key}', flush=True)
    NT = {p: len(data[p]['test']['y']) for p in range(N_PHASE)}
    print('\n融合方法对比（受影响鱼种修好后，按测试样本数加权；配对检验相对 product）')
    for eta in ['1', '0.9']:
        rows = [(d, NT[int(p)]) for kk, x in res.items() if f'eta{eta}/' in kk for p, d in x['per'].items()]
        print(f'  η={eta}  ({len(rows)} 个实例)')
        for m in ['expert_only'] + RULES + LEARN:
            rr = [(d, n) for d, n in rows if m in d]
            if not rr:
                continue
            v = sum(d[m] * n for d, n in rr) / sum(n for _, n in rr)
            dd = np.array([d['product'] - d[m] for d, _ in rr])
            p = stats.ttest_1samp(dd, 0).pvalue if m != 'product' and np.any(dd != 0) else float('nan')
            print(f'    {m:13s} {v:6.2f}   product 领先 {dd.mean():+.2f}（{int((dd > 0).sum())}/{len(dd)} 为正，p={p:.2g}）')


if __name__ == '__main__':
    main()
