"""
文章 A 对比方法：把已发表的缺失模态方法改造到"模态不完整的物种增量学习"设定
（同一冻结特征、同一回放 + 回放蒸馏、同一缺失时间表、同样 30 epoch）。

  MMIN    (Zhao et al., ACL 2021)  : 缺失模态想象。表示空间学 g_a2v / g_v2a 重建网络；完整样本随机丢一路训练
                                     重建（MSE + 循环一致）和"想象融合"分类；缺失样本用想象表示融合。
  ShaSpec (Wang et al., CVPR 2023) : 共享编码器 + 模态专属编码器；r_m = spec_m + shared(x_m)；
                                     缺失模态用可用模态的 shared 特征顶替；DAO（共享特征 L1 对齐）+ DCO（专属特征模态分类）。
  MAP     (Lee et al., CVPR 2023)  : 缺失感知提示。可学习缺失 token 替换缺失输入 + 按缺失类型的可学习提示加到融合特征；
                                     完整样本做模态 dropout 让 token/提示学到东西。
每个方法的 "+PL"：设备恢复后用同样的无标签完整数据做常规伪标签微调（老师 = 模型在缺失模式下的预测，
  keep 0.8，伪标签样本以完整模态训练 + 回放 + 回放蒸馏）——检验提升是否只来自多用了无标签数据。
测试：T1 恢复后（模态齐全）/ T2 一直缺（按缺失模式）。
"""
import os
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from framework import branch
from s3_cot import DEV, N_PHASE, Norm, deploy, load_all, schedule
from s3_ours import MODS, balanced_idx, pseudo_label
from common import C
from paths import RESULTS  # noqa: E402


def mlp(d=256):
    return nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, d))


class MMIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.ModuleDict({'a': branch(), 'v': branch()})
        self.g = nn.ModuleDict({'a2v': mlp(), 'v2a': mlp()})
        self.h = nn.Linear(512, C)

    def forward(self, a, v, m, aux=False):
        za, zv = self.f['a'](a), self.f['v'](v)
        ia, iv = self.g['v2a'](zv), self.g['a2v'](za)
        ma, mv = m[:, :1].float(), m[:, 1:].float()
        ua, uv = ma * za + (1 - ma) * ia, mv * zv + (1 - mv) * iv
        lo = self.h(torch.cat([ua, uv], 1))
        if not aux:
            return lo
        full = m.all(1)
        rec = 0
        if full.any():
            rec = F.mse_loss(iv[full], zv[full].detach()) + F.mse_loss(ia[full], za[full].detach()) + \
                0.5 * (F.mse_loss(self.g['v2a'](iv[full]), za[full].detach()) +
                       F.mse_loss(self.g['a2v'](ia[full]), zv[full].detach()))
        return lo, rec


class ShaSpec(nn.Module):
    def __init__(self):
        super().__init__()
        self.sp = nn.ModuleDict({'a': branch(), 'v': branch()})
        self.sh = branch()
        self.dco = nn.Linear(256, 2)
        self.h = nn.Linear(512, C)

    def forward(self, a, v, m, aux=False):
        sha, shv = self.sh(a), self.sh(v)
        spa, spv = self.sp['a'](a), self.sp['v'](v)
        ma, mv = m[:, :1].float(), m[:, 1:].float()
        ra = ma * (spa + sha) + (1 - ma) * shv
        rv = mv * (spv + shv) + (1 - mv) * sha
        lo = self.h(torch.cat([ra, rv], 1))
        if not aux:
            return lo
        full = m.all(1)
        dao = F.l1_loss(sha[full], shv[full]) if full.any() else 0
        dco = 0
        for x, flag, lab in ((spa, m[:, 0], 0), (spv, m[:, 1], 1)):
            if flag.any():
                dco = dco + F.cross_entropy(self.dco(x[flag]), torch.full((int(flag.sum()),), lab, device=DEV))
        return lo, 0.1 * dao + 0.1 * dco


class MAP(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.ModuleDict({'a': branch(), 'v': branch()})
        self.tok = nn.ParameterDict({'a': nn.Parameter(torch.zeros(1024)), 'v': nn.Parameter(torch.zeros(1024))})
        self.prompt = nn.Parameter(torch.zeros(3, 512))   # 0 完整 1 缺音频 2 缺视频
        self.h = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, C))

    def forward(self, a, v, m, aux=False):
        ma, mv = m[:, :1].float(), m[:, 1:].float()
        a = ma * a + (1 - ma) * self.tok['a'][None]
        v = mv * v + (1 - mv) * self.tok['v'][None]
        t = (~m[:, 0]).long() * 1 + (~m[:, 1]).long() * 2
        z = torch.cat([self.f['a'](a), self.f['v'](v)], 1) + self.prompt[t.clamp(max=2)]
        lo = self.h(z)
        return (lo, 0) if aux else lo


METHODS = {'MMIN': MMIN, 'ShaSpec': ShaSpec, 'MAP': MAP}


def drop_view(m, g, p=0.5):
    """完整样本以概率 p 随机屏蔽一路（三种方法训练缺失鲁棒性都需要）。"""
    m = m.clone()
    full = m.all(1)
    kill = full & (torch.rand(len(m), generator=g).to(DEV) < p)
    side = torch.rand(len(m), generator=g).to(DEV) < 0.5
    m[kill & side, 0] = False
    m[kill & ~side, 1] = False
    return m


def train(model, old, cur, mem, epochs, lr, g, kd=1.0, bs=256):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(cur['y'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            a, v, y, m = cur['a'][b], cur['v'][b], cur['y'][b], cur['m'][b]
            nb = len(b)
            if mem is not None:
                r = torch.randint(len(mem['y']), (nb,), generator=g).to(DEV)
                a, v = torch.cat([a, mem['a'][r]]), torch.cat([v, mem['v'][r]])
                y, m = torch.cat([y, mem['y'][r]]), torch.cat([m, mem['m'][r]])
            # 原始可用模式 + 随机丢一路的视角，两个都算分类损失
            lo, aux = model(a, v, m, aux=True)
            md = drop_view(m, g)
            lo_d = model(a, v, md)
            loss = F.cross_entropy(lo, y) + F.cross_entropy(lo_d, y) + aux
            if old is not None and mem is not None and kd > 0:
                with torch.no_grad():
                    to = old(a[nb:], v[nb:], m[nb:])
                loss = loss + kd * 4 * F.kl_div(F.log_softmax(lo[nb:] / 2, 1), F.softmax(to / 2, 1), reduction='batchmean')
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()


@torch.no_grad()
def evaluate(model, data, norm, sched, split='test'):
    model.eval()
    out = {'T1': {}, 'T2': {}}
    for ph in range(N_PHASE):
        d = data[ph][split]
        a, v = norm('a', d['a']), norm('v', d['v'])
        full = torch.ones(len(a), 2, dtype=torch.bool, device=DEV)
        ma, mv = MODS[sched[ph]]
        part = torch.tensor([[ma, mv]], device=DEV).expand(len(a), 2)
        out['T1'][ph] = 100 * (model(a, v, full).argmax(1) == d['y']).float().mean().item()
        out['T2'][ph] = 100 * (model(a, v, part).argmax(1) == d['y']).float().mean().item()
    return out


def run(data, sched, seed, meth, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = METHODS[meth]().to(DEV)
    mem = None
    for ph in range(N_PHASE):
        d = data[ph]['train']
        ma, mv = MODS[sched[ph]]
        a = norm('a', d['a']) if ma else torch.zeros_like(d['a'])
        v = norm('v', d['v']) if mv else torch.zeros_like(d['v'])
        m = torch.tensor([[ma, mv]], device=DEV).expand(len(d['y']), 2).clone()
        cur = dict(a=a, v=v, y=d['y'], m=m)
        old = copy.deepcopy(model).eval() if mem is not None else None
        train(model, old, cur, mem, args.epochs, args.lr, g, kd=args.kd)
        idx = balanced_idx(d['y'], args.mem, g)
        new = {k: cur[k][idx] for k in cur}
        mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}
    res = {'base': evaluate(model, data, norm, sched)}
    miss = [p for p in range(N_PHASE) if sched[p] != 'av']
    if miss and args.pl:
        dep = deploy(data, miss, 1.0, seed, norm)
        q = copy.deepcopy(model)
        old = copy.deepcopy(model).eval()
        A, V, Y = [], [], []
        for k in miss:
            ma, mv = MODS[sched[k]]
            part = torch.tensor([[ma, mv]], device=DEV).expand(len(dep[k]['a']), 2)
            with torch.no_grad():
                model.eval()
                p = model(dep[k]['a'], dep[k]['v'], part).softmax(1)
            sel, yh = pseudo_label(p, 0.8)
            A.append(dep[k]['a'][sel]); V.append(dep[k]['v'][sel]); Y.append(yh)
        Y = torch.cat(Y)
        cur = dict(a=torch.cat(A), v=torch.cat(V), y=Y, m=torch.ones(len(Y), 2, dtype=torch.bool, device=DEV))
        train(q, old, cur, mem, 20, 5e-4, g, kd=args.kd)
        res['pl'] = evaluate(q, data, norm, sched)
    return res


def wavg(data, per, ps):
    n = {p: len(data[p]['test']['y']) for p in ps}
    return sum(per[p] * n[p] for p in ps) / sum(n.values()) if ps else float('nan')


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--methods', default='MMIN,ShaSpec,MAP')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--epochs', type=int, default=30)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--mem', type=int, default=400)
    pa.add_argument('--kd', type=float, default=1.0)
    pa.add_argument('--pl', type=int, default=1)
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_baselines.json'))
    args = pa.parse_args()
    data = load_all()
    res = {}
    for sc in args.schedules.split(','):
        print(f'\n===== {sc}', flush=True)
        for meth in args.methods.split(','):
            runs = []
            for seed in map(int, args.seeds.split(',')):
                sched = schedule(sc, seed)
                r = run(data, sched, seed, meth, args)
                r['sched'] = sched
                runs.append(r)
                torch.cuda.empty_cache()
            res[f'{sc}/{meth}'] = runs
            for v in ['base', 'pl']:
                if v not in runs[0] and v == 'pl':
                    continue
                ms = []
                for r in runs:
                    if v not in r:
                        continue
                    miss = [p for p in range(N_PHASE) if r['sched'][p] != 'av']
                    comp = [p for p in range(N_PHASE) if r['sched'][p] == 'av']
                    ms.append((wavg(data, r[v]['T1'], miss), wavg(data, r[v]['T2'], miss),
                               wavg(data, r[v]['T1'], comp), wavg(data, r[v]['T1'], range(N_PHASE))))
                ms = np.mean(ms, 0)
                name = meth + ('+PL' if v == 'pl' else '')
                print(f'  {name:12s} 缺模态物种 恢复后 {ms[0]:6.2f} 一直缺 {ms[1]:6.2f} | 完整物种 {ms[2]:6.2f} | 全部 {ms[3]:6.2f}',
                      flush=True)
            json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
