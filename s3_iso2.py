"""
第 3 步（隔离版 v2）：更好的伪标签 / 跨模态协同训练。基础 = s3_iso（共享网络冻结，物种专属专家，验证集门控）。
在 s3_iso 选出的配置（keep 0.8，50 epoch，2 轮，lr 5e-4）上加：
  soft : 所有无标签样本对老师软概率做 KL 蒸馏（温度 T），硬伪标签 CE 只用高置信部分
  aug  : 学生输入加特征噪声 + dropout（强增强），老师看干净输入（一致性正则，FixMatch 式）
  da   : 分布对齐：老师概率乘 (物种类先验 / 老师平均预测)，类先验来自该物种学习时的标注数据
  bi   : 双向协同训练：第 2 轮起，物种专属的可用分支副本也用晚融合伪标签训练（缺失模态反过来教可用模态）
每个配置同时算 val 和 test：val 上选，test 报告。
"""
import os
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn.functional as F

import s3_cot as S
from s3_cot import DEV, N_PHASE, OTHER, build, deploy, load_all, schedule, single_sc
from s3_iso import Expert, acc, wavg
from s3_ours import pseudo_label
from common import C
from paths import RESULTS  # noqa: E402

MODES = ['avail', 'late', 'late_av', 'av']


class SpExpert(torch.nn.Module):
    """物种专属：缺失分支 + 头 + 融合头；bi 时再加可用分支副本 + 头。"""

    def __init__(self, model, s, bi):
        super().__init__()
        self.s, self.o, self.bi = s, OTHER[s], bi
        self.ex = Expert(model, self.o)
        if bi:
            self.fs = copy.deepcopy(model.f[s])
            self.hs = copy.deepcopy(model.h[s])

    def forward(self, model, xs, xo):
        if self.bi:
            zs = self.fs(xs)
            ls = self.hs(zs)
        else:
            with torch.no_grad():
                model.eval()
                zs = model.f[self.s](xs)
                ls = model.h[self.s](zs)
        lo, lav = self.ex(zs, xo)
        return ls, lo, lav


def nz(q):
    return q / q.sum(1, keepdim=True)


@torch.no_grad()
def probs4(model, sp, a, v):
    sp.eval()
    xs, xo = (a, v) if sp.s == 'a' else (v, a)
    ls, lo, lav = sp(model, xs, xo)
    ps, po, pav = ls.softmax(1), lo.softmax(1), lav.softmax(1)
    return dict(avail=ps, late=nz(ps * po), late_av=nz(ps * po * pav), av=pav)


def strong(x, cfg, g):
    if not cfg['aug']:
        return x
    noise = torch.randn(x.shape, generator=g).to(DEV) * cfg['sigma']
    mask = (torch.rand(x.shape, generator=g).to(DEV) > cfg['pdrop']).float() / (1 - cfg['pdrop'])
    return (x + noise) * mask


def fit(model, dep, s, prior, cfg, g):
    sp = SpExpert(model, s, cfg['bi']).to(DEV)
    xs, xo = (dep['a'], dep['v']) if s == 'a' else (dep['v'], dep['a'])
    n_all = len(xs)
    for rnd in range(cfg['rounds']):
        p = probs4(model, sp, dep['a'], dep['v'])
        T = p['avail'] if rnd == 0 else p['late']
        if cfg['da']:
            T = nz(T * (prior / T.mean(0))[None])
        sel, yh = pseudo_label(T, min(1.0, cfg['keep'] + 0.1 * rnd))
        hard = torch.full((n_all,), -1, dtype=torch.long, device=DEV)
        hard[sel] = yh
        train_s = cfg['bi'] and rnd >= 1
        params = list(sp.ex.parameters()) + (list(sp.fs.parameters()) + list(sp.hs.parameters()) if train_s else [])
        opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=1e-4)
        idx_pool = torch.arange(n_all, device=DEV) if cfg['soft'] else sel
        n, bs = len(idx_pool), 256
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'] * ((n + bs - 1) // bs))
        for _ in range(cfg['epochs']):
            sp.train()
            perm = idx_pool[torch.randperm(n, generator=g).to(DEV)]
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                ls, lo, lav = sp(model, strong(xs[b], cfg, g) if train_s else xs[b], strong(xo[b], cfg, g))
                y, hm = hard[b], hard[b] >= 0
                loss = 0
                if hm.any():
                    loss = F.cross_entropy(lo[hm], y[hm]) + F.cross_entropy(lav[hm], y[hm])
                    if train_s:
                        loss = loss + F.cross_entropy(ls[hm], y[hm])
                if cfg['soft']:
                    t = nz(T[b] ** (1 / cfg['temp']))
                    loss = loss + cfg['w_soft'] * (F.kl_div(F.log_softmax(lo, 1), t, reduction='batchmean') +
                                                   F.kl_div(F.log_softmax(lav, 1), t, reduction='batchmean'))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
    return sp


BASE = dict(keep=0.8, epochs=50, lr=5e-4, rounds=2, soft=0, aug=0, da=0, bi=0,
            temp=1.0, w_soft=1.0, sigma=0.3, pdrop=0.2)
VARIANTS = {
    'base': {},
    'soft': dict(soft=1),
    'aug': dict(aug=1),
    'da': dict(da=1),
    'bi': dict(bi=1),
    'bi+aug': dict(bi=1, aug=1),
    'soft+aug+da': dict(soft=1, aug=1, da=1),
    'all': dict(soft=1, aug=1, da=1, bi=1),
    'all_r3': dict(soft=1, aug=1, da=1, bi=1, rounds=3),
    'all_r4': dict(soft=1, aug=1, da=1, bi=1, rounds=4),
}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--fracs', default='1.0')
    pa.add_argument('--variants', default=','.join(VARIANTS))
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step3_iso2.json'))
    args0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd_cl=1.0, kd=1.0, kd_st=1.0)
    data = load_all()
    variants = args0.variants.split(',')
    res = {}
    for sc in args0.schedules.split(','):
        for seed in map(int, args0.seeds.split(',')):
            sched = schedule(sc, seed)
            miss = [p for p in range(N_PHASE) if sched[p] != 'av']
            r = {'sched': sched, 'single': {}, 'MA': {}}
            for split in ['val', 'test']:
                S.SPLIT[0] = split
                r['single'][split] = single_sc(data, sched, seed, args)
            model, mem, norm, g = build(data, sched, seed, args)
            model.eval()
            for split in ['val', 'test']:
                per = {}
                with torch.no_grad():
                    for ph in range(N_PHASE):
                        d = data[ph][split]
                        out = model(norm('a', d['a']), norm('v', d['v']))
                        per[ph] = acc(out['av' if sched[ph] == 'av' else sched[ph]], d['y'])
                r['MA'][split] = per
            for frac in map(float, args0.fracs.split(',')):
                dep = deploy(data, miss, frac, seed, norm)
                for var in variants:
                    cfg = dict(BASE, **VARIANTS[var])
                    key = f'f{frac:g}/{var}'
                    r[key] = {}
                    for k in miss:
                        prior = torch.bincount(data[k]['train']['y'], minlength=C).float().to(DEV)
                        prior = prior / prior.sum()
                        gg = torch.Generator().manual_seed(seed * 1000 + k)
                        sp = fit(model, dep[k], sched[k], prior, cfg, gg)
                        r[key][k] = {}
                        for split in ['val', 'test']:
                            d = data[k][split]
                            p = probs4(model, sp, norm('a', d['a']), norm('v', d['v']))
                            r[key][k][split] = {m: acc(p[m], d['y']) for m in MODES}
                        del sp
            res[f'{sc}/{seed}'] = r
            print(f'done {sc} {seed}', flush=True)
            json.dump(res, open(args0.out, 'w'))

    def miss_acc(r, key, split, n_split='test'):
        miss = [p for p in range(N_PHASE) if r['sched'][p] != 'av']
        per = {k: r[key][k][split][max(MODES, key=lambda m: r[key][k]['val'][m])] for k in miss}
        return wavg(data, split, per, miss)

    for frac in map(float, args0.fracs.split(',')):
        print(f'\n== frac {frac:g}   缺模态物种（恢复后，门控），val / test')
        for sc in args0.schedules.split(','):
            rs = [v for k, v in res.items() if k.startswith(sc + '/')]
            miss_l = [[p for p in range(N_PHASE) if r['sched'][p] != 'av'] for r in rs]
            single = np.mean([wavg(data, 'test', r['single']['test'], m) for r, m in zip(rs, miss_l)])
            print(f'  {sc}: 单模态 test {single:.2f}')
            for var in variants:
                key = f'f{frac:g}/{var}'
                print(f'    {var:12s} val {np.mean([miss_acc(r, key, "val") for r in rs]):6.2f}  '
                      f'test {np.mean([miss_acc(r, key, "test") for r in rs]):6.2f}', flush=True)
        print('  三个时间表平均:')
        for var in variants:
            key = f'f{frac:g}/{var}'
            allr = list(res.values())
            print(f'    {var:12s} val {np.mean([miss_acc(r, key, "val") for r in allr]):6.2f}  '
                  f'test {np.mean([miss_acc(r, key, "test") for r in allr]):6.2f}')


if __name__ == '__main__':
    main()
