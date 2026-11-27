"""
文章 A 第 3 步（改进版）：恢复后跨模态协同训练（co-training）。

先用 s3_ours 的模态感知持续学习（MA）训练 7 个物种；然后设备恢复，缺模态物种有无标签完整数据。
变体：
  pl     : s3_ours 的做法（可用头打伪标签，三个头都训练）
  cot    : 跨模态蒸馏：可用头打伪标签，只训练原本缺失的那一路头（视角独立，错误不相关），
           下一轮老师 = 可用头 × 缺失头 的乘积（晚融合）；三个头最后再用伪标签训练融合头（cot+av）
推理（缺模态物种、恢复后）：
  av   : 融合头
  late : 可用头 × 缺失头（归一化乘积）
  mean3: 三个头概率平均
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

from framework import DEV, N_PHASE, FusionNet, Norm, load_all
from s2_missing import schedule
from s3_ours import MODS, balanced_idx, probs, pseudo_label, train
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}
SPLIT = ['test']


def wavg(data, per, ps):
    n = {p: len(data[p][SPLIT[0]]['y']) for p in ps}
    return sum(per[p] * n[p] for p in ps) / sum(n.values()) if ps else float('nan')


def comb(p, s, mode):
    if mode == 'av':
        return p['av']
    if mode == 'avail':
        return p[s]
    if mode == 'late':
        q = p['a'] * p['v']
        return q / q.sum(1, keepdim=True)
    if mode == 'late_av':
        q = p['a'] * p['v'] * p['av']
        return q / q.sum(1, keepdim=True)
    return (p['a'] + p['v'] + p['av']) / 3


def evaluate(model, data, norm, sched, mode):
    out = {'T1': {}, 'T2': {}}
    with torch.no_grad():
        for ph in range(N_PHASE):
            te = data[ph][SPLIT[0]]
            p = probs(model, norm('a', te['a']), norm('v', te['v']))
            s = sched[ph]
            pt1 = p['av'] if s == 'av' else comb(p, s, mode)
            pt2 = p['av'] if s == 'av' else p[s]
            for k, pp in (('T1', pt1), ('T2', pt2)):
                out[k][ph] = 100 * (pp.argmax(1) == te['y']).float().mean().item()
    return out


def single_sc(data, sched, seed, args):
    """同条件单模态参照：纯 mod 模型只在该模态可用的物种上依次学习（同样回放 + 蒸馏），
    返回缺模态物种上的逐物种准确率（缺视频物种用纯音频模型，缺音频物种用纯视频模型）。"""
    from framework import train_phase
    out = {}
    for mod in sorted({sched[p] for p in range(N_PHASE) if sched[p] != 'av'}):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        norm = Norm(data)
        model = FusionNet(mod).to(DEV)
        mem = None
        for ph in range(N_PHASE):
            if mod not in sched[ph]:
                continue
            d = data[ph]['train']
            cur = dict(a=norm('a', d['a']), v=norm('v', d['v']), y=d['y'])
            old = copy.deepcopy(model).eval() if (mem is not None and args.kd_cl > 0) else None
            args.kd = args.kd_cl if old is not None else 0.0
            train_phase(model, cur, mem, args, g, old)
            idx = balanced_idx(d['y'], args.mem, g)
            new = {k: cur[k][idx] for k in cur}
            mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}
        args.kd = args.kd_st
        model.eval()
        with torch.no_grad():
            for ph in range(N_PHASE):
                if sched[ph] == mod:
                    te = data[ph][SPLIT[0]]
                    p = model(norm('a', te['a']), norm('v', te['v']))[mod].argmax(1)
                    out[ph] = 100 * (p == te['y']).float().mean().item()
    return out


def summarize(data, o, sched, sper):
    miss = [p for p in range(N_PHASE) if sched[p] != 'av']
    comp = [p for p in range(N_PHASE) if sched[p] == 'av']
    return dict(T1_miss=wavg(data, o['T1'], miss), T2_miss=wavg(data, o['T2'], miss),
                T1_comp=wavg(data, o['T1'], comp), T1_all=wavg(data, o['T1'], range(N_PHASE)),
                single_miss=wavg(data, sper, miss), per=o)


def build(data, sched, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet('av').to(DEV)
    mem = None
    for ph in range(N_PHASE):
        d = data[ph]['train']
        ma, mv = MODS[sched[ph]]
        a = norm('a', d['a']) if ma else torch.zeros_like(d['a'])
        v = norm('v', d['v']) if mv else torch.zeros_like(d['v'])
        m = torch.tensor([[ma, mv]], device=DEV).expand(len(d['y']), 2).clone()
        cur = dict(a=a, v=v, y=d['y'], m=m)
        if mem is None or args.kd_cl == 0:
            train(model, cur, mem, args.epochs, args.lr, args, g, drop=args.drop)
        else:
            train_kd(model, copy.deepcopy(model).eval(), cur, mem, args.epochs, args.lr, args, g, kd=args.kd_cl)
        idx = balanced_idx(d['y'], args.mem, g)
        new = {k: cur[k][idx] for k in cur}
        mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}
    return model, mem, norm, g


def deploy(data, miss, frac, seed, norm):
    dep = {}
    for k in miss:
        tr = data[k]['train']
        gg = torch.Generator().manual_seed(seed * 100 + k)
        idx = torch.randperm(len(tr['y']), generator=gg)[:max(50, int(frac * len(tr['y'])))].to(DEV)
        dep[k] = dict(a=norm('a', tr['a'][idx]), v=norm('v', tr['v'][idx]), y_true=tr['y'][idx])
    return dep


def train_kd(model, old, cur, mem, epochs, lr, args, g, kd=None):
    """伪标签样本 CE（按掩码）+ 回放样本 CE + 回放样本上对自训练前模型三个头的 KD（防遗忘）。"""
    import torch.nn.functional as F
    from s3_ours import masked_loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    n, bs = len(cur['y']), args.bs
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    old.eval()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            r = torch.randint(len(mem['y']), (len(b),), generator=g).to(DEV)
            a, v = torch.cat([cur['a'][b], mem['a'][r]]), torch.cat([cur['v'][b], mem['v'][r]])
            y, m = torch.cat([cur['y'][b], mem['y'][r]]), torch.cat([cur['m'][b], mem['m'][r]])
            out = model(a, v)
            loss = masked_loss(out, y, m)
            kd_w = args.kd if kd is None else kd
            if kd_w > 0:
                with torch.no_grad():
                    to = old(mem['a'][r], mem['v'][r])
                nb, mr = len(b), mem['m'][r]
                for h, w in (('a', mr[:, 0]), ('v', mr[:, 1]), ('av', mr.all(1))):
                    w = w.float()
                    if w.sum() > 0:
                        kl = F.kl_div(F.log_softmax(out[h][nb:] / 2, 1), F.softmax(to[h] / 2, 1), reduction='none').sum(1)
                        loss = loss + kd_w * 4 * (kl * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()


def self_train(model, dep, sched, miss, mem, variant, args, g):
    q = copy.deepcopy(model)
    old = copy.deepcopy(model)

    def train(q, cur, mem, epochs, lr, args, g):  # noqa: F811
        train_kd(q, old, cur, mem, epochs, lr, args, g)
    for rnd in range(args.rounds):
        A, V, Y, M = [], [], [], []
        for k in miss:
            s, o = sched[k], OTHER[sched[k]]
            p = probs(q, dep[k]['a'], dep[k]['v'])
            if variant == 'oracle':
                sel, yh = torch.arange(len(dep[k]['y_true']), device=DEV), dep[k]['y_true']
            elif variant == 'pl':
                sel, yh = pseudo_label(p[s] if rnd == 0 else (p[s] + p['av']) / 2, args.keep)
            else:  # cot
                sel, yh = pseudo_label(p[s] if rnd == 0 else comb(p, s, 'late'), min(1.0, args.keep + args.keep_inc * rnd))
            n = len(sel)
            if variant == 'cot':
                m = torch.zeros(n, 2, dtype=torch.bool, device=DEV)
                m[:, 0 if o == 'a' else 1] = True       # 只训练缺失那一路的头
            else:
                m = torch.ones(n, 2, dtype=torch.bool, device=DEV)
            A.append(dep[k]['a'][sel]); V.append(dep[k]['v'][sel]); Y.append(yh); M.append(m)
        cur = dict(a=torch.cat(A), v=torch.cat(V), y=torch.cat(Y), m=torch.cat(M))
        train(q, cur, mem, args.st_epochs, args.st_lr, args, g)
    if variant == 'cot' and args.cot_av:
        # 最后用晚融合（两个单模态头的乘积）打伪标签，训练融合头
        A, V, Y = [], [], []
        for k in miss:
            p = probs(q, dep[k]['a'], dep[k]['v'])
            sel, yh = pseudo_label(comb(p, sched[k], 'late'), args.keep_av)
            A.append(dep[k]['a'][sel]); V.append(dep[k]['v'][sel]); Y.append(yh)
        Y = torch.cat(Y)
        cur = dict(a=torch.cat(A), v=torch.cat(V), y=Y, m=torch.ones(len(Y), 2, dtype=torch.bool, device=DEV))
        train(q, cur, mem, args.st_epochs, args.st_lr, args, g)
    return q


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--epochs', type=int, default=30)
    pa.add_argument('--bs', type=int, default=256)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--wd', type=float, default=1e-4)
    pa.add_argument('--mem', type=int, default=400)
    pa.add_argument('--drop', type=float, default=0.0)
    pa.add_argument('--fracs', default='0.1,0.3,1.0')
    pa.add_argument('--variants', default='cot')
    pa.add_argument('--keep', type=float, default=0.5)
    pa.add_argument('--keep_inc', type=float, default=0.2)
    pa.add_argument('--keep_av', type=float, default=0.8)
    pa.add_argument('--cot_av', type=int, default=1)
    pa.add_argument('--rounds', type=int, default=3)
    pa.add_argument('--st_epochs', type=int, default=10)
    pa.add_argument('--st_lr', type=float, default=5e-4)
    pa.add_argument('--modes', default='av')
    pa.add_argument('--kd_st', type=float, default=1.0, help='自训练时回放蒸馏权重')
    pa.add_argument('--kd_cl', type=float, default=1.0, help='持续学习时回放蒸馏权重')
    pa.add_argument('--split', default='test')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step3_v2.json'))
    args = pa.parse_args()
    args.kd = args.kd_st
    SPLIT[0] = args.split
    data = load_all()
    seeds = list(map(int, args.seeds.split(',')))
    res = {}
    for sc in args.schedules.split(','):
        runs = []
        for i, seed in enumerate(seeds):
            sched = schedule(sc, seed)
            miss = [p for p in range(N_PHASE) if sched[p] != 'av']
            sper = single_sc(data, sched, seed, args)
            model, mem, norm, g = build(data, sched, seed, args)
            r = {'MA': summarize(data, evaluate(model, data, norm, sched, 'avail'), sched, sper)}
            if miss:
                for frac in map(float, args.fracs.split(',')):
                    dep = deploy(data, miss, frac, seed, norm)
                    for var in args.variants.split(','):
                        q = self_train(model, dep, sched, miss, mem, var, args, g)
                        for mode in args.modes.split(','):
                            r[f'{var}/f{frac:g}/{mode}'] = summarize(data, evaluate(q, data, norm, sched, mode), sched, sper)
                        del q
                        torch.cuda.empty_cache()
            runs.append(r)
        res[sc] = runs
        keys = [k for k in runs[0] if all(k in r for r in runs)]
        print(f'\n===== {sc}  单模态参照 {np.mean([r["MA"]["single_miss"] for r in runs]):.2f}', flush=True)
        for key in keys:
            m = {k: np.mean([r[key][k] for r in runs]) for k in ['T1_miss', 'T2_miss', 'T1_comp', 'T1_all']}
            print(f'  {key:20s} 缺模态物种 恢复后 {m["T1_miss"]:6.2f} 一直缺 {m["T2_miss"]:6.2f} '
                  f'| 完整物种 {m["T1_comp"]:6.2f} | 全部 {m["T1_all"]:6.2f}', flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
