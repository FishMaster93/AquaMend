"""
文章 A 常规框架（不用 HAIL）：冻结的 S3D 视频特征 + CNN14-MV2 音频特征（已缓存，1024-d），
可训练的模态分支 + 融合头，经验回放做物种增量学习（7 个 phase，每个 phase 一个物种，4 个强度类）。

模型 FusionNet：
  音频分支 f_a: 1024 -> 512 -> 256，视频分支 f_v: 同结构
  头：h_a(f_a)、h_v(f_v)、h_av([f_a, f_v])，都是 4 类
  mods='av'：loss = CE(h_av) + CE(h_a) + CE(h_v)，预测用 h_av
  mods='a' / 'v'：单模态模型，只有一个分支和头
持续学习策略：
  ft     : 逐 phase 直接微调（下界）
  er     : 经验回放，每个 phase 存 mem 条（类均衡）样本，训练时每个 batch 拼一半回放样本
  joint  : 所有 phase 一起训练（上界）
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import C, DEV, N_PHASE, load_all  # noqa: E402
from paths import RESULTS  # noqa: E402


def branch(d_in=1024, h=512, d_out=256, p=0.3):
    return nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(h, d_out), nn.LayerNorm(d_out), nn.ReLU(), nn.Dropout(p))


class FusionNet(nn.Module):
    def __init__(self, mods='av'):
        super().__init__()
        self.mods = mods
        self.f = nn.ModuleDict({m: branch() for m in mods})
        self.h = nn.ModuleDict({m: nn.Linear(256, C) for m in mods})
        if mods == 'av':
            self.h['av'] = nn.Linear(512, C)

    def forward(self, a, v):
        z = {}
        if 'a' in self.mods:
            z['a'] = self.f['a'](a)
        if 'v' in self.mods:
            z['v'] = self.f['v'](v)
        out = {m: self.h[m](z[m]) for m in z}
        if self.mods == 'av':
            out['av'] = self.h['av'](torch.cat([z['a'], z['v']], 1))
        return out

    def main_head(self):
        return 'av' if self.mods == 'av' else self.mods


class Norm:
    """用 phase 0 训练集的统计量做标准化（之后固定）。"""

    def __init__(self, data):
        self.s = {}
        for m in 'av':
            x = data[0]['train'][m]
            self.s[m] = (x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6))

    def __call__(self, m, x):
        mu, sd = self.s[m]
        return (x - mu) / sd


def class_balanced_idx(y, n, g):
    per = n // C
    idx = []
    for c in range(C):
        ic = (y == c).nonzero().squeeze(1)
        ic = ic[torch.randperm(len(ic), generator=g, device='cpu').to(DEV)][:per]
        idx.append(ic)
    return torch.cat(idx)


def train_phase(model, cur, mem, args, g, old=None):
    """cur / mem: dict(a, v, y)（已标准化），mem 可为 None。"""
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(cur['y'])
    bs = args.bs
    steps = args.epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for ep in range(args.epochs):
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            a, v, y = cur['a'][b], cur['v'][b], cur['y'][b]
            if mem is not None:
                r = torch.randint(len(mem['y']), (len(b),), generator=g).to(DEV)
                a, v, y = torch.cat([a, mem['a'][r]]), torch.cat([v, mem['v'][r]]), torch.cat([y, mem['y'][r]])
            out = model(a, v)
            loss = sum(F.cross_entropy(o, y) for o in out.values())
            kd = getattr(args, 'kd', 0.0)
            if old is not None and kd > 0 and mem is not None:
                nb = len(b)
                with torch.no_grad():
                    to = old(a[nb:], v[nb:])
                for h in out:
                    loss = loss + kd * 4 * F.kl_div(F.log_softmax(out[h][nb:] / 2, 1), F.softmax(to[h] / 2, 1),
                                                    reduction='batchmean')
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()


@torch.no_grad()
def evaluate(model, data, norm, upto=N_PHASE, head=None):
    model.eval()
    head = head or model.main_head()
    accs, c_all, n_all = {}, 0, 0
    for ph in range(upto):
        te = data[ph]['test']
        p = model(norm('a', te['a']), norm('v', te['v']))[head].argmax(1)
        c = (p == te['y']).sum().item()
        accs[ph] = 100 * c / len(p)
        c_all += c
        n_all += len(p)
    return dict(all=100 * c_all / n_all, per=accs)


def run(data, mods, strategy, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet(mods).to(DEV)

    def prep(d):
        return dict(a=norm('a', d['a']), v=norm('v', d['v']), y=d['y'])

    if strategy == 'joint':
        cur = {k: torch.cat([prep(data[p]['train'])[k] for p in range(N_PHASE)]) for k in ['a', 'v', 'y']}
        train_phase(model, cur, None, args, g)
        return dict(final=evaluate(model, data, norm), aia=None)
    mem, inc = None, []
    for ph in range(N_PHASE):
        cur = prep(data[ph]['train'])
        old = None
        if mem is not None and getattr(args, 'kd', 0) > 0:
            old = copy.deepcopy(model).eval()
        train_phase(model, cur, mem if strategy == 'er' else None, args, g, old)
        inc.append(evaluate(model, data, norm, upto=ph + 1)['all'])
        if strategy == 'er':
            idx = class_balanced_idx(cur['y'], args.mem, g)
            new = {k: cur[k][idx] for k in cur}
            mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}
    r = dict(final=evaluate(model, data, norm), aia=float(np.mean(inc)))
    if mods == 'av':  # 融合模型里的单模态头，作为参考
        r['head_a'] = evaluate(model, data, norm, head='a')
        r['head_v'] = evaluate(model, data, norm, head='v')
    return r


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--mods', default='av,a,v')
    pa.add_argument('--strategies', default='ft,er,joint')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--epochs', type=int, default=15)
    pa.add_argument('--bs', type=int, default=256)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--wd', type=float, default=1e-4)
    pa.add_argument('--mem', type=int, default=400, help='每个 phase 存的回放样本数')
    pa.add_argument('--kd', type=float, default=0.0, help='回放样本上对上一阶段模型的蒸馏权重')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step1.json'))
    args = pa.parse_args()
    data = load_all()
    res = {}
    for st in args.strategies.split(','):
        for mods in args.mods.split(','):
            runs = []
            for seed in map(int, args.seeds.split(',')):
                r = run(data, mods, st, seed, args)
                runs.append(r)
                extra = f' | head_a {r["head_a"]["all"]:.2f} head_v {r["head_v"]["all"]:.2f}' if 'head_a' in r else ''
                print(f'{st:5s} {mods:2s} seed{seed} final {r["final"]["all"]:.2f} '
                      f'per {" ".join(f"{x:.1f}" for x in r["final"]["per"].values())}{extra}', flush=True)
            res[f'{st}/{mods}'] = runs
            print(f'  >> {st:5s} {mods:2s} final {np.mean([r["final"]["all"] for r in runs]):.2f} '
                  f'± {np.std([r["final"]["all"] for r in runs]):.2f}', flush=True)
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
