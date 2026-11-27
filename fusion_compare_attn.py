"""
实验 A 补充：基于注意力的融合（学习类）。与 fusion_compare.py 相同设置（η = 1.0 / 0.9，两个时间表，3 seed）。
  attn_pl  : 两分支 256 维特征各投影为一个 token（+ 模态嵌入）→ 一层多头自注意力 + 前馈 → 平均 → 分类；用伪标签训练
  attn_lab : 同上，用坏时两路完整的有标签样本训练（η < 1）
补回分支在 D_U 上的特征一律用交叉拟合的折外特征（每个样本由没见过它的学生给出），避免泄露。
同时重算 product 作对照（同一专家、同一学生）。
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
D = 256


class AttnFuse(nn.Module):
    def __init__(self, heads=4):
        super().__init__()
        self.ps, self.po = nn.Linear(D, D), nn.Linear(D, D)
        self.emb = nn.Parameter(torch.zeros(2, D))
        self.att = nn.MultiheadAttention(D, heads, batch_first=True, dropout=0.1)
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.out = nn.Linear(D, C)

    def forward(self, fs, fo):
        t = torch.stack([self.ps(fs), self.po(fo)], 1) + self.emb[None]
        h = self.ln1(t + self.att(t, t, t, need_weights=False)[0])
        h = self.ln2(h + self.ff(h))
        return self.out(h.mean(1))


def train_attn(fs, fo, y, g, epochs=60, bs=256):
    m = AttnFuse().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(y)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(m(fs[b], fo[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def crossfit_feats(model, o, x, yh, args, g, xl, yl, K=2):
    """交叉拟合学生：返回 折外 logits、折外特征、模型列表。"""
    n = len(x)
    fold = torch.randperm(n, generator=g).to(DEV) % K
    oof_z = torch.zeros(n, C, device=DEV)
    oof_f = torch.zeros(n, D, device=DEV)
    ms = []
    for f in range(K):
        tr = fold != f
        m = TH.train_corrected(TH.Student(model, o).to(DEV), x[tr], yh[tr], torch.eye(C, device=DEV), args, g, xl, yl)
        with torch.no_grad():
            oof_f[fold == f] = m.f(x[fold == f])
            oof_z[fold == f] = m.h(oof_f[fold == f])
        ms.append(m)
    return oof_z, oof_f, ms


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
        zs_val, fs_U, fs_te = expert(norm(s, va[s])), expert.f(dep[s]), expert.f(norm(s, te[s]))
        zs_U, zs_te = expert.h(fs_U), expert.h(fs_te)
    tau = TH.fit_temperature_nll(zs_val, va['y'])
    yh = zs_U.argmax(1)
    _, fo_U, ms = crossfit_feats(model, o, dep[o], yh, args, g, xl, yl)
    with torch.no_grad():
        fo_te = torch.stack([m.f(norm(o, te[o])) for m in ms]).mean(0)
        zo_te = torch.stack([m(norm(o, te[o])) for m in ms]).mean(0)
    acc = lambda z: 100 * (z.argmax(1) == te['y']).float().mean().item()  # noqa: E731
    out = {'product': acc((zs_te / tau).softmax(1) * zo_te.softmax(1) / pi[None])}
    a = train_attn(fs_U, fo_U, yh, g)
    with torch.no_grad():
        out['attn_pl'] = acc(a(fs_te, fo_te))
    if full.sum() >= 20:
        with torch.no_grad():
            fs_l = expert.f(norm(s, t[s][full]))
            fo_l = torch.stack([m.f(norm(o, t[o][full])) for m in ms]).mean(0)
        a = train_attn(fs_l, fo_l, t['y'][full], g)
        with torch.no_grad():
            out['attn_lab'] = acc(a(fs_te, fo_te))
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.9')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'fusion_compare_attn.json'))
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
    print('\n注意力融合对比（受影响鱼种修好后；配对检验相对 product）')
    for eta in ['1', '0.9']:
        rows = [(d, NT[int(p)]) for kk, x in res.items() if f'eta{eta}/' in kk for p, d in x['per'].items()]
        print(f'  η={eta}  ({len(rows)} 个实例)')
        for m in ['product', 'attn_pl', 'attn_lab']:
            rr = [(d, n) for d, n in rows if m in d]
            if not rr:
                continue
            v = sum(d[m] * n for d, n in rr) / sum(n for _, n in rr)
            dd = np.array([d['product'] - d[m] for d, _ in rr])
            p = stats.ttest_1samp(dd, 0).pvalue if m != 'product' else float('nan')
            print(f'    {m:9s} {v:6.2f}   product 领先 {dd.mean():+.2f}（{int((dd > 0).sum())}/{len(dd)} 为正，p={p:.2g}）')


if __name__ == '__main__':
    main()
