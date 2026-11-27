"""
文章 A 改进：(A) 轻量物种专属模块；(B) ShaSpec 式共享+专属骨干。
方法主体同 s3_iso2 'all'（模态感知增量学习 + 物种隔离补学 + 双向跨模态协同训练 + 验证集门控）。

(A) light:
  full  : 完整复制分支（现做法）
  lora8 : 分支冻结，只加 rank-8 LoRA + LayerNorm + 头
  last  : 只训练分支最后一层 Linear + LayerNorm + 头
  物种专属参数 = 可训练参数（冻结部分与共享网络相同，不必另存）。
(B) backbone:
  mlp : 原 FusionNet（模态专属分支）
  ss  : 每个模态表示 = 专属分支(x_m) + 共享分支(x_m)；共享分支两个模态都训练（ShaSpec 式），
        缺失时只走可用模态（不做共享特征顶替，保持模态感知）。
"""
import os
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn

import s3_cot as S
import s3_iso2 as I
from framework import C, FusionNet, branch
from s3_cot import DEV, N_PHASE, build, deploy, load_all, schedule
from s3_iso import acc, wavg
from paths import RESULTS  # noqa: E402


# ---------------- (B) 共享 + 专属骨干 ----------------
class SumBranch(nn.Module):
    def __init__(self, spec, shared):
        super().__init__()
        self.spec, self.shared = spec, shared

    def forward(self, x):
        return self.spec(x) + self.shared(x)


class FusionNetSS(FusionNet):
    def __init__(self, mods='av'):
        nn.Module.__init__(self)
        self.mods = mods
        sh = branch()
        self.f = nn.ModuleDict({m: SumBranch(branch(), sh) for m in mods})
        self.h = nn.ModuleDict({m: nn.Linear(256, C) for m in mods})
        if mods == 'av':
            self.h['av'] = nn.Linear(512, C)


# ---------------- (A) 轻量专属模块 ----------------
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.s


def loraize(mod, r):
    for name, ch in mod.named_children():
        if isinstance(ch, nn.Linear):
            setattr(mod, name, LoRALinear(ch, r))
        else:
            loraize(ch, r)


def lighten(branch_mod, light):
    if light == 'full':
        return
    if light == 'spec':   # 只训练专属分支：冻结共享分支副本
        if isinstance(branch_mod, SumBranch):
            for p in branch_mod.shared.parameters():
                p.requires_grad_(False)
        return
    if light.startswith('lora'):
        loraize(branch_mod, int(light[4:]))
        return
    if light == 'last':
        lins = [m for m in branch_mod.modules() if isinstance(m, nn.Linear)]
        for m in lins[:-1]:
            for p in m.parameters():
                p.requires_grad_(False)


def make_spexpert(light):
    base_cls = I.SpExpert.__mro__[0] if not hasattr(I, '_SpExpert0') else I._SpExpert0

    class SpLite(base_cls):
        def __init__(self, model, s, bi):
            super().__init__(model, s, bi)
            lighten(self.ex.f, light)
            if bi:
                lighten(self.fs, light)
    return SpLite


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--backbones', default='mlp,ss')
    pa.add_argument('--lights', default='full,lora8,last')
    pa.add_argument('--frac', type=float, default=1.0)
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_light.json'))
    args0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd_cl=1.0, kd=1.0, kd_st=1.0)
    I._SpExpert0 = I.SpExpert
    data = load_all()
    iso = json.load(open(os.path.join(RESULTS, 'A_step3_iso2.json')))   # 同条件单模态参照（同 seed）
    cfg = dict(I.BASE, soft=1, aug=1, da=1, bi=1)
    res = {}
    for bb in args0.backbones.split(','):
        S.FusionNet = FusionNetSS if bb == 'ss' else FusionNet
        for sc in args0.schedules.split(','):
            for seed in map(int, args0.seeds.split(',')):
                sched = schedule(sc, seed)
                miss = [p for p in range(N_PHASE) if sched[p] != 'av']
                model, mem, norm, g = build(data, sched, seed, args)
                model.eval()
                r = {'sched': sched, 'single': iso[f'{sc}/{seed}']['single'], 'MA': {}}
                for split in ['val', 'test']:
                    with torch.no_grad():
                        r['MA'][split] = {}
                        for ph in range(N_PHASE):
                            d = data[ph][split]
                            out = model(norm('a', d['a']), norm('v', d['v']))
                            r['MA'][split][ph] = acc(out['av' if sched[ph] == 'av' else sched[ph]], d['y'])
                dep = deploy(data, miss, args0.frac, seed, norm)
                for light in args0.lights.split(','):
                    I.SpExpert = make_spexpert(light)
                    r[light] = {}
                    for k in miss:
                        prior = torch.bincount(data[k]['train']['y'], minlength=C).float().to(DEV)
                        prior = prior / prior.sum()
                        sp = I.fit(model, dep[k], sched[k], prior, cfg, torch.Generator().manual_seed(seed * 1000 + k))
                        r[light][k] = {'params': n_trainable(sp)}
                        for split in ['val', 'test']:
                            d = data[k][split]
                            p = I.probs4(model, sp, norm('a', d['a']), norm('v', d['v']))
                            r[light][k][split] = {m: acc(p[m], d['y']) for m in I.MODES}
                        del sp
                    I.SpExpert = I._SpExpert0
                res[f'{bb}/{sc}/{seed}'] = r
                print(f'done {bb} {sc} {seed}', flush=True)
                json.dump(res, open(args0.out, 'w'), indent=1)

    def gate(e):
        return e['test'][max(I.MODES, key=lambda m: e['val'][m])]

    print('\n缺模态物种（恢复后，test，门控） | 完整物种 | 全部 | 每物种专属参数')
    for bb in args0.backbones.split(','):
        for sc in args0.schedules.split(','):
            rs = [v for k, v in res.items() if k.startswith(f'{bb}/{sc}/')]
            miss_l = [[p for p in range(N_PHASE) if r['sched'][p] != 'av'] for r in rs]
            comp_l = [[p for p in range(N_PHASE) if r['sched'][p] == 'av'] for r in rs]
            single = np.mean([wavg(data, 'test', {int(k): v for k, v in r['single']['test'].items()}, m) for r, m in zip(rs, miss_l)])
            ma = np.mean([wavg(data, 'test', r['MA']['test'], m) for r, m in zip(rs, miss_l)])
            comp = np.mean([wavg(data, 'test', r['MA']['test'], c) for r, c in zip(rs, comp_l)])
            line = f'  {bb:3s} {sc:10s} 单模态 {single:5.2f} MA {ma:5.2f} 完整 {comp:5.2f} |'
            for light in args0.lights.split(','):
                ms, alls, ps = [], [], []
                for r, m in zip(rs, miss_l):
                    per = dict(r['MA']['test'])
                    for k in m:
                        per[k] = gate(r[light][k])
                        ps.append(r[light][k]['params'])
                    ms.append(wavg(data, 'test', per, m))
                    alls.append(wavg(data, 'test', per, range(N_PHASE)))
                line += f' {light} {np.mean(ms):5.2f}/{np.mean(alls):5.2f} ({np.mean(ps) / 1e3:.0f}k) |'
            print(line, flush=True)


if __name__ == '__main__':
    main()
