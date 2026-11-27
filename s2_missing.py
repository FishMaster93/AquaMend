"""
文章 A 第 2 步：训练时某些物种缺一个模态，常规补全做法（常规融合框架 + 经验回放，不用 HAIL）。

缺失时间表（phase 0 总是完整）：paper = [av, a, av, v, av, av, av]；rand_p0.3 / rand_p0.5。
'a' 表示该物种学习时只有音频（视频缺失），'v' 反之。回放池里存的也是补全后的样本。

常规做法（缺的那一路怎么补）：
  full       : 不缺（上界）
  zero       : 补 0
  blank      : 补真实缺失特征（黑画面/静音过编码器）
  mean       : 补之前完整数据的模态均值
  gen        : 跨模态生成器（随机投影 + 闭式 ridge，用之前完整物种的累积统计量）生成伪模态
  gen_aug    : gen + 完整物种训练时额外加 (a, ĝ(a)) / (ĝ(v), v) 生成副本（2 折交叉拟合），
               让融合网络学会使用生成特征 —— 常规"生成伪模态+融合"的公平版本
  blank_drop : blank + 完整物种训练时额外加 (a, 空白v) / (空白a, v) 副本（模态 dropout）

两种测试协议（只对缺模态物种不同）：
  T1 恢复后：测试时模态齐全（设定 1）
  T2 一直缺：测试时缺的那一路用同样方式补（设定 2）
单模态参照：缺视频的物种用纯音频模型、缺音频的物种用纯视频模型（同 seed、模态齐全训练 7 个 phase，偏乐观）。
"""
import argparse
import copy
import json
import os
import random

import numpy as np
import torch

from framework import DEV, N_PHASE, FusionNet, Norm, class_balanced_idx, load_all, train_phase
from common import C, RP, blank_like  # noqa: F401
from paths import RESULTS  # noqa: E402

METHODS = ['full', 'zero', 'blank', 'mean', 'gen', 'gen_aug', 'blank_drop']


def schedule(name, seed):
    if name == 'paper':
        return ['av', 'a', 'av', 'v', 'av', 'av', 'av']
    p = float(name.split('_p')[1])
    rng = random.Random(seed)
    return ['av'] + [('av' if rng.random() >= p else rng.choice(['a', 'v'])) for _ in range(N_PHASE - 1)]


class XGen:
    """累积统计量的跨模态闭式生成器 src -> tgt（随机投影 + ReLU + ridge）。"""

    def __init__(self, lam=100.0, D=4096, seed=0):
        self.rp, self.lam = RP(1024, D, seed), lam
        self.A = torch.zeros(D + 1, D + 1, device=DEV)
        self.B = torch.zeros(D + 1, 1024, device=DEV)

    def stats(self, x, t):
        X = self.rp(x)
        return X.T @ X, X.T @ t

    def update(self, x, t):
        A, B = self.stats(x, t)
        self.A += A
        self.B += B

    def solve(self, A, B):
        return torch.linalg.solve(A + self.lam * torch.eye(len(A), device=DEV), B)

    def __call__(self, x):
        return self.rp(x) @ self.solve(self.A, self.B)

    def crossfit(self, x, t, seed):
        """当前物种 2 折交叉拟合：每折用 之前统计量 + 另一折 生成。"""
        fold = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(DEV) % 2
        out = torch.empty_like(t)
        for f in range(2):
            tr, te = fold != f, fold == f
            A, B = self.stats(x[tr], t[tr])
            out[te] = self.rp(x[te]) @ self.solve(self.A + A, self.B + B)
        return out


class Filler:
    def __init__(self, method):
        self.method = method
        self.g = {'v': XGen(seed=1), 'a': XGen(seed=2)}  # g['v']: a->v
        self.sum = {'a': 0, 'v': 0}
        self.n = 0

    def see_complete(self, a, v):
        self.sum['a'] = self.sum['a'] + a.sum(0)
        self.sum['v'] = self.sum['v'] + v.sum(0)
        self.n += len(a)
        if self.method.startswith('gen'):
            self.g['v'].update(a, v)
            self.g['a'].update(v, a)

    def fill(self, miss, src):
        """miss: 缺的模态；src: 另一个模态的原始特征。"""
        m = self.method
        if m == 'zero':
            return torch.zeros_like(src)
        if m in ('blank', 'blank_drop'):
            return blank_like(miss, src)
        if m == 'mean':
            return (self.sum[miss] / self.n)[None].expand_as(src).clone()
        return self.g[miss](src)


def run(data, sched, method, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet('av').to(DEV)
    fl = Filler(method)
    if method == 'full':
        sched = ['av'] * N_PHASE
    mem = None
    for ph in range(N_PHASE):
        d = data[ph]['train']
        a, v, y = d['a'], d['v'], d['y']
        if sched[ph] == 'av':
            if method == 'gen_aug' and fl.n > 0:
                gv = fl.g['v'].crossfit(a, v, seed * 10 + ph)
                ga = fl.g['a'].crossfit(v, a, seed * 10 + ph + 5)
                ta, tv, ty = torch.cat([a, a, ga]), torch.cat([v, gv, v]), torch.cat([y, y, y])
            elif method == 'blank_drop':
                ta, tv, ty = torch.cat([a, a, blank_like('a', a)]), torch.cat([v, blank_like('v', v), v]), torch.cat([y, y, y])
            else:
                ta, tv, ty = a, v, y
            fl.see_complete(a, v)
        elif sched[ph] == 'a':
            ta, tv, ty = a, fl.fill('v', a), y
        else:
            ta, tv, ty = fl.fill('a', v), v, y
        cur = dict(a=norm('a', ta), v=norm('v', tv), y=ty)
        old = copy.deepcopy(model).eval() if (mem is not None and args.kd > 0) else None
        train_phase(model, cur, mem, args, g, old)
        n0 = len(y)  # 回放只存原始样本（补全后的），不存增广副本
        idx = class_balanced_idx(cur['y'][:n0], args.mem, g)
        new = {k: cur[k][:n0][idx] for k in cur}
        mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}
    model.eval()
    out = {}
    with torch.no_grad():
        for proto in ['T1', 'T2']:
            per = {}
            for ph in range(N_PHASE):
                te = data[ph]['test']
                a, v = te['a'], te['v']
                if proto == 'T2' and sched[ph] == 'a':
                    v = fl.fill('v', a)
                elif proto == 'T2' and sched[ph] == 'v':
                    a = fl.fill('a', v)
                p = model(norm('a', a), norm('v', v))['av'].argmax(1)
                per[ph] = 100 * (p == te['y']).float().mean().item()
            out[proto] = per
    return out


def wavg(data, per, ps):
    n = {p: len(data[p]['test']['y']) for p in ps}
    return sum(per[p] * n[p] for p in ps) / sum(n.values()) if ps else float('nan')


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--methods', default=','.join(METHODS))
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--epochs', type=int, default=30)
    pa.add_argument('--bs', type=int, default=256)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--wd', type=float, default=1e-4)
    pa.add_argument('--mem', type=int, default=400)
    pa.add_argument('--kd', type=float, default=1.0)
    pa.add_argument('--single', default=os.path.join(RESULTS, 'A_step1_v2.json'))
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step2_v2.json'))
    args = pa.parse_args()
    data = load_all()
    single = json.load(open(args.single))
    seeds = list(map(int, args.seeds.split(',')))
    res = {}
    for sc in args.schedules.split(','):
        print(f'\n===== schedule {sc}', flush=True)
        rows = {}
        for meth in args.methods.split(','):
            rs = []
            for i, seed in enumerate(seeds):
                sched = schedule(sc, seed)
                o = run(data, sched, meth, seed, args)
                miss = [p for p in range(N_PHASE) if sched[p] != 'av']
                comp = [p for p in range(N_PHASE) if sched[p] == 'av']
                # 单模态参照：缺视频 -> 纯音频模型；缺音频 -> 纯视频模型（step1 的同 seed 结果）
                sper = {p: single[f'er/{sched[p]}'][i]['final']['per'][str(p)] for p in miss}
                r = dict(sched=sched, per=o,
                         T1_miss=wavg(data, o['T1'], miss), T2_miss=wavg(data, o['T2'], miss),
                         T1_comp=wavg(data, o['T1'], comp), T1_all=wavg(data, o['T1'], range(N_PHASE)),
                         single_miss=wavg(data, sper, miss))
                rs.append(r)
                torch.cuda.empty_cache()
            res[f'{sc}/{meth}'] = rs
            m = {k: np.mean([r[k] for r in rs]) for k in ['T1_miss', 'T2_miss', 'T1_comp', 'T1_all', 'single_miss']}
            rows[meth] = m
            print(f'  {meth:10s} 缺模态物种: T1(恢复) {m["T1_miss"]:6.2f}  T2(一直缺) {m["T2_miss"]:6.2f}  '
                  f'| 单模态 {m["single_miss"]:6.2f} | 完整物种 {m["T1_comp"]:6.2f} | 全部 {m["T1_all"]:6.2f}', flush=True)
            json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
