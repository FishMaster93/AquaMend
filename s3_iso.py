"""
文章 A 第 3 步（隔离版）：恢复后物种专属的跨模态补学 + 验证集门控。

1) 先用 s3_cot.build 做模态感知持续学习（MA），共享网络之后完全冻结 -> 完整物种结果与 MA 完全一致，零遗忘。
2) 设备恢复后，对每个缺模态物种 k（学习时可用模态 s，缺失模态 o）：
     复制共享的缺失分支 f_o、单模态头 h_o、融合头 h_av 得到物种专属的 f_o^k、h_o^k、h_av^k（只训练这几个）；
     老师 = 共享的可用头 h_s，在无标签完整数据上打伪标签（类均衡按 margin 保留 keep 比例），可迭代 rounds 轮
     （第 2 轮起老师 = h_s × h_o^k 晚融合）；
     损失 = CE(h_o^k(f_o^k(x_o))) + CE(h_av^k([f_s(x_s), f_o^k(x_o)]))，f_s 冻结。
3) 推理（物种已知，与 MA 屏蔽一致）：
     late = h_s × h_o^k；av = h_av^k；late_av = 三者乘积
     gate = 在验证集上为每个物种在 {avail(只用可用模态), late, late_av, av} 中选最好的 —— 保证 ≥ 可用模态（在验证集意义上）
每个配置同时算 val 和 test：在 val 上选配置，报告 test。
"""
import argparse
import copy
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import s3_cot as S
from s3_cot import DEV, N_PHASE, OTHER, build, deploy, load_all, schedule, single_sc
from s3_ours import pseudo_label
from paths import RESULTS  # noqa: E402

MODES = ['avail', 'late', 'late_av', 'av']


class Expert(torch.nn.Module):
    def __init__(self, model, o):
        super().__init__()
        self.o = o
        self.f = copy.deepcopy(model.f[o])
        self.h = copy.deepcopy(model.h[o])
        self.hav = copy.deepcopy(model.h['av'])

    def forward(self, zs, xo):
        zo = self.f(xo)
        zz = torch.cat([zs, zo], 1) if self.o == 'v' else torch.cat([zo, zs], 1)
        return self.h(zo), self.hav(zz)


@torch.no_grad()
def shared(model, s, x):
    model.eval()
    z = model.f[s](x)
    return z, model.h[s](z).softmax(1)


@torch.no_grad()
def species_probs(model, ex, s, a, v):
    xs, xo = (a, v) if s == 'a' else (v, a)
    zs, ps = shared(model, s, xs)
    ex.eval()
    lo, lav = ex(zs, xo)
    po, pav = lo.softmax(1), lav.softmax(1)

    def nz(q):
        return q / q.sum(1, keepdim=True)
    return dict(avail=ps, late=nz(ps * po), late_av=nz(ps * po * pav), av=pav)


def fit_expert(model, dep, s, cfg, g):
    o = OTHER[s]
    ex = Expert(model, o).to(DEV)
    xs, xo = (dep['a'], dep['v']) if s == 'a' else (dep['v'], dep['a'])
    zs, ps = shared(model, s, xs)
    for rnd in range(cfg['rounds']):
        teacher = ps if rnd == 0 else species_probs(model, ex, s, dep['a'], dep['v'])['late']
        sel, yh = pseudo_label(teacher, min(1.0, cfg['keep'] + 0.1 * rnd))
        opt = torch.optim.AdamW(ex.parameters(), lr=cfg['lr'], weight_decay=1e-4)
        n, bs = len(sel), 256
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'] * ((n + bs - 1) // bs))
        for _ in range(cfg['epochs']):
            ex.train()
            perm = sel[torch.randperm(n, generator=g).to(DEV)]
            lab = torch.empty(len(xs), dtype=torch.long, device=DEV)
            lab[sel] = yh
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                lo, lav = ex(zs[b], xo[b])
                loss = F.cross_entropy(lo, lab[b]) + F.cross_entropy(lav, lab[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
    return ex


def acc(p, y):
    return 100 * (p.argmax(1) == y).float().mean().item()


def wavg(data, split, per, ps):
    n = {p: len(data[p][split]['y']) for p in ps}
    return sum(per[p] * n[p] for p in ps) / sum(n.values()) if ps else float('nan')


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--fracs', default='0.1,0.3,1.0')
    pa.add_argument('--keeps', default='0.6,0.8,1.0')
    pa.add_argument('--epochs', default='20,50')
    pa.add_argument('--lrs', default='5e-4,1e-3')
    pa.add_argument('--rounds', default='1,2')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step3_iso.json'))
    args0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd_cl=1.0, kd=1.0, kd_st=1.0)
    data = load_all()
    cfgs = [dict(keep=k, epochs=e, lr=lr, rounds=r) for k, e, lr, r in itertools.product(
        map(float, args0.keeps.split(',')), map(int, args0.epochs.split(',')),
        map(float, args0.lrs.split(',')), map(int, args0.rounds.split(',')))]
    res = {}
    for sc in args0.schedules.split(','):
        for seed in map(int, args0.seeds.split(',')):
            sched = schedule(sc, seed)
            miss = [p for p in range(N_PHASE) if sched[p] != 'av']
            comp = [p for p in range(N_PHASE) if sched[p] == 'av']
            r = {'sched': sched, 'single': {}, 'MA': {}}
            for split in ['val', 'test']:
                S.SPLIT[0] = split
                r['single'][split] = single_sc(data, sched, seed, args)
            model, mem, norm, g = build(data, sched, seed, args)
            model.eval()
            for split in ['val', 'test']:   # MA：缺模态物种用可用头，完整物种用融合头
                per = {}
                with torch.no_grad():
                    for ph in range(N_PHASE):
                        d = data[ph][split]
                        out = model(norm('a', d['a']), norm('v', d['v']))
                        per[ph] = acc(out['av' if sched[ph] == 'av' else sched[ph]], d['y'])
                r['MA'][split] = per
            for frac in map(float, args0.fracs.split(',')):
                dep = deploy(data, miss, frac, seed, norm)
                for ci, cfg in enumerate(cfgs):
                    key = f'f{frac:g}/c{ci}'
                    r[key] = {}
                    for k in miss:
                        ex = fit_expert(model, dep[k], sched[k], cfg, g)
                        r[key][k] = {}
                        for split in ['val', 'test']:
                            d = data[k][split]
                            p = species_probs(model, ex, sched[k], norm('a', d['a']), norm('v', d['v']))
                            r[key][k][split] = {m: acc(p[m], d['y']) for m in MODES}
                        del ex
            res[f'{sc}/{seed}'] = r
            print(f'done {sc} {seed}', flush=True)
            json.dump(dict(cfgs=cfgs, res=res), open(args0.out, 'w'))

    # ---------- 汇总：在 val 上选（配置, 推理方式），报告 test ----------
    def miss_acc(r, key, mode, split):
        miss = [p for p in range(N_PHASE) if r['sched'][p] != 'av']
        if mode == 'gate':
            per = {k: r[key][k][split][max(MODES, key=lambda m: r[key][k]['val'][m])] for k in miss}
        else:
            per = {k: r[key][k][split][mode] for k in miss}
        return wavg(data, split, per, miss)

    runs = list(res.values())
    for frac in map(float, args0.fracs.split(',')):
        best = max(((ci, m) for ci in range(len(cfgs)) for m in MODES[1:] + ['gate']),
                   key=lambda cm: np.mean([miss_acc(r, f'f{frac:g}/c{cm[0]}', cm[1], 'val') for r in runs]))
        print(f'\nfrac {frac:g} 验证集选出: {cfgs[best[0]]} 推理={best[1]}')
        for sc in args0.schedules.split(','):
            rs = [v for k, v in res.items() if k.startswith(sc + '/')]

            def m_of(fn):
                return np.mean([fn(r) for r in rs])

            def miss_list(r):
                return [p for p in range(N_PHASE) if r['sched'][p] != 'av']

            def comp_list(r):
                return [p for p in range(N_PHASE) if r['sched'][p] == 'av']
            single = m_of(lambda r: wavg(data, 'test', r['single']['test'], miss_list(r)))
            ma = m_of(lambda r: wavg(data, 'test', r['MA']['test'], miss_list(r)))
            ours = m_of(lambda r: miss_acc(r, f'f{frac:g}/c{best[0]}', best[1], 'test'))
            gate = m_of(lambda r: miss_acc(r, f'f{frac:g}/c{best[0]}', 'gate', 'test'))
            comp = m_of(lambda r: wavg(data, 'test', r['MA']['test'], comp_list(r)))

            def all_acc(r, mode):
                per = dict(r['MA']['test'])
                for k in miss_list(r):
                    per[k] = r[f'f{frac:g}/c{best[0]}'][k]['test'][mode] if mode != 'gate' else \
                        r[f'f{frac:g}/c{best[0]}'][k]['test'][max(MODES, key=lambda m: r[f'f{frac:g}/c{best[0]}'][k]['val'][m])]
                return wavg(data, 'test', per, range(N_PHASE))
            print(f'  {sc:10s} 缺模态物种(测试): 单模态 {single:6.2f} | MA {ma:6.2f} | 我们({best[1]}) {ours:6.2f} | '
                  f'我们+gate {gate:6.2f} || 完整物种 {comp:6.2f}（=MA） | 全部: MA {m_of(lambda r: all_acc(r, "avail")):6.2f} '
                  f'我们 {m_of(lambda r: all_acc(r, best[1])):6.2f}')


if __name__ == '__main__':
    main()
