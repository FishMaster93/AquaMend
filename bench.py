"""
文章 A 统一基准流程：模态不完整的物种增量学习 + 设备恢复后的无标签补学。

数据划分（每个 phase = 一个物种）：
  不受影响物种：train 全部有标签、两路完整。
  受影响物种（时间表中 'a' = 只剩音频、'v' = 只剩视频）：train 随机切成互不重叠的两部分
    坏的时候 L（比例 1-u）：有标签；其中 η 比例的样本缺一路，缺的那一路记录为真实空白特征
                           （黑画面/静音过编码器），并带可用标记 m；
    修好之后 U（比例 u）  ：两路完整、无标签，只在恢复阶段使用，取其中 ρ 比例。
  测试：T1 修好后（受影响物种两路完整）；T2 仍缺（受影响物种按其缺失模态送空白 / 屏蔽）。
  防泄露：受影响物种没有"两路完整的带标签验证集"，我们的方法固定用晚融合推理，不做带标签门控；
          超参数沿用之前的默认配置，不在本流程里调。

方法：
  single_a / single_v : 同条件单模态（只用有该模态的样本，回放 + 回放蒸馏）
  upper               : 从不缺失（L 部分两路完整、带标签）
  blank / gen         : 普通融合网络，缺失样本送空白特征 / 跨模态生成特征
  MMIN / ShaSpec / MAP: 已发表方法（按样本掩码处理缺失）；+PL：恢复阶段对 U 打伪标签后整体微调
  ours                : ShaSpec 式骨干 + 模态感知学习（按样本屏蔽）+ 恢复阶段物种专属模块
                        + 双向跨模态协同训练（软标签/一致性/类比例校正），推理 = 晚融合
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

from framework import DEV, N_PHASE, FusionNet, Norm, load_all, train_phase  # 先加 pilots 路径
from common import C, blank_like
import s3_iso2 as I
from s2_missing import Filler, schedule
from s3_cot import train_kd
from s3_ours import balanced_idx, pseudo_label
from s3_ours import train as train_masked
from s5_baselines import METHODS
from s5_baselines import train as train_bl
from s7_light import FusionNetSS
from paths import RESULTS, SESSIONS  # noqa: E402

COL = {'a': 1, 'v': 0}
SPLIT_MODE = 'random'   # 'random'：随机切片段；'time'：按录制场次时间先后切
_SES = {}


def _sessions():
    if not _SES:
        _SES.update(torch.load(SESSIONS))
    return _SES   # 时间表 'a'（只剩音频）-> 视频缺失 -> m 的第 1 列为 False


# ---------------------------------------------------------------- 数据划分
def make_task(data, sched, eta, u, seed):
    task = {}
    for ph in range(N_PHASE):
        d = data[ph]['train']
        n = len(d['y'])
        g = torch.Generator().manual_seed(seed * 100 + ph)
        perm = torch.randperm(n, generator=g).to(DEV)
        affected = sched[ph] != 'av'
        if affected and SPLIT_MODE == 'time':
            # 按录制场次的时间先后：前面的场次 = 坏的时候（L），后面的场次 = 修好之后（U）
            ses = torch.tensor([a * 2 + b for a, b in _sessions()[ph]], device=DEV)
            uniq = torch.unique(ses)                       # 已升序 = 时间先后
            cnt = torch.stack([(ses == q).sum() for q in uniq]).cumsum(0)
            cut = uniq[int((cnt < (1 - u) * n).sum())]     # 累计样本达到 (1-u)·n 的场次之后为修好期
            L = perm[ses[perm] <= cut]
            U = perm[ses[perm] > cut]
        elif affected:
            nu = int(u * n)
            U, L = perm[:nu], perm[nu:]
        else:
            U, L = None, perm
        a, v, y = d['a'][L].clone(), d['v'][L].clone(), d['y'][L]
        m = torch.ones(len(L), 2, dtype=torch.bool, device=DEV)
        if affected:
            k = int(round(eta * len(L)))
            mi = torch.randperm(len(L), generator=g).to(DEV)[:k]
            m[mi, COL[sched[ph]]] = False
            a[~m[:, 0]] = blank_like('a', a[~m[:, 0]])
            v[~m[:, 1]] = blank_like('v', v[~m[:, 1]])
        task[ph] = dict(a=a, v=v, y=y, m=m, a_full=d['a'][L], v_full=d['v'][L],
                        U=None if U is None else dict(a=d['a'][U], v=d['v'][U], y_true=d['y'][U]))
    return task


def pool(task, ph, rho, seed, norm):
    U = task[ph]['U']
    n = len(U['y_true'])
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 7 + ph))[:max(50, int(rho * n))].to(DEV)
    return dict(a=norm('a', U['a'][idx]), v=norm('v', U['v'][idx]), y_true=U['y_true'][idx])


def test_inputs(data, ph, sched, proto):
    te = data[ph]['test']
    a, v = te['a'], te['v']
    m = torch.ones(len(a), 2, dtype=torch.bool, device=DEV)
    if proto == 'T2' and sched[ph] != 'av':
        m[:, COL[sched[ph]]] = False
        a = torch.where(m[:, :1], a, blank_like('a', a))
        v = torch.where(m[:, 1:], v, blank_like('v', v))
    return a, v, m, te['y']


def acc(p, y):
    return 100 * (p.argmax(1) == y).float().mean().item()


def new_mem(cur, n_mem, g):
    idx = balanced_idx(cur['y'], n_mem, g)
    return {k: cur[k][idx] for k in cur}


def cat_mem(mem, new):
    return new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}


# ---------------------------------------------------------------- 参照：单模态、上界
def run_single(data, task, sched, mod, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet(mod).to(DEV)
    mem = None
    col = 0 if mod == 'a' else 1
    for ph in range(N_PHASE):
        t = task[ph]
        keep = t['m'][:, col]
        if keep.sum() == 0:
            continue
        cur = dict(a=norm('a', t['a'][keep]), v=norm('v', t['v'][keep]), y=t['y'][keep])
        old = copy.deepcopy(model).eval() if mem is not None else None
        train_phase(model, cur, mem, args, g, old)
        mem = cat_mem(mem, new_mem(cur, args.mem, g))
    model.eval()
    with torch.no_grad():
        return {ph: acc(model(norm('a', data[ph]['test']['a']), norm('v', data[ph]['test']['v']))[mod], data[ph]['test']['y'])
                for ph in range(N_PHASE)}


def run_upper(data, task, sched, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet('av').to(DEV)
    mem = None
    for ph in range(N_PHASE):
        t = task[ph]
        cur = dict(a=norm('a', t['a_full']), v=norm('v', t['v_full']), y=t['y'])
        old = copy.deepcopy(model).eval() if mem is not None else None
        train_phase(model, cur, mem, args, g, old)
        mem = cat_mem(mem, new_mem(cur, args.mem, g))
    model.eval()
    with torch.no_grad():
        return {ph: acc(model(norm('a', data[ph]['test']['a']), norm('v', data[ph]['test']['v']))['av'], data[ph]['test']['y'])
                for ph in range(N_PHASE)}


# ---------------------------------------------------------------- 常规补全：blank / gen
def run_fill(data, task, sched, method, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet('av').to(DEV)
    fl = Filler(method)
    mem = None
    for ph in range(N_PHASE):
        t = task[ph]
        a, v, m = t['a'].clone(), t['v'].clone(), t['m']
        full = m.all(1)
        if full.any():
            fl.see_complete(a[full], v[full])
        if method == 'gen' and fl.n > 0:
            if (~m[:, 1]).any():
                v[~m[:, 1]] = fl.fill('v', a[~m[:, 1]])
            if (~m[:, 0]).any():
                a[~m[:, 0]] = fl.fill('a', v[~m[:, 0]])
        cur = dict(a=norm('a', a), v=norm('v', v), y=t['y'])
        old = copy.deepcopy(model).eval() if mem is not None else None
        train_phase(model, cur, mem, args, g, old)
        mem = cat_mem(mem, new_mem(cur, args.mem, g))
    model.eval()
    out = {'T1': {}, 'T2': {}}
    with torch.no_grad():
        for proto in ['T1', 'T2']:
            for ph in range(N_PHASE):
                a, v, m, y = test_inputs(data, ph, sched, proto)
                if method == 'gen' and proto == 'T2' and sched[ph] != 'av':
                    if sched[ph] == 'a':
                        v = fl.fill('v', a)
                    else:
                        a = fl.fill('a', v)
                out[proto][ph] = acc(model(norm('a', a), norm('v', v))['av'], y)
    return out


# ---------------------------------------------------------------- 已发表方法（+PL）
def run_published(data, task, sched, meth, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = METHODS[meth]().to(DEV)
    mem = None
    for ph in range(N_PHASE):
        t = task[ph]
        cur = dict(a=norm('a', t['a']), v=norm('v', t['v']), y=t['y'], m=t['m'])
        old = copy.deepcopy(model).eval() if mem is not None else None
        train_bl(model, old, cur, mem, args.epochs, args.lr, g, kd=args.kd)
        mem = cat_mem(mem, new_mem(cur, args.mem, g))

    def evaluate(mdl):
        mdl.eval()
        out = {'T1': {}, 'T2': {}}
        with torch.no_grad():
            for proto in ['T1', 'T2']:
                for ph in range(N_PHASE):
                    a, v, m, y = test_inputs(data, ph, sched, proto)
                    out[proto][ph] = acc(mdl(norm('a', a), norm('v', v), m), y)
        return out
    res = {'base': evaluate(model)}
    aff = [p for p in range(N_PHASE) if sched[p] != 'av']
    if aff:
        q, old = copy.deepcopy(model), copy.deepcopy(model).eval()
        A, V, Y = [], [], []
        for k in aff:
            dep = pool(task, k, 1.0, seed, norm)
            mm = torch.ones(len(dep['a']), 2, dtype=torch.bool, device=DEV)
            mm[:, COL[sched[k]]] = False
            with torch.no_grad():
                model.eval()
                p = model(dep['a'], dep['v'], mm).softmax(1)
            sel, yh = pseudo_label(p, 0.8)
            A.append(dep['a'][sel]); V.append(dep['v'][sel]); Y.append(yh)
        Y = torch.cat(Y)
        cur = dict(a=torch.cat(A), v=torch.cat(V), y=Y, m=torch.ones(len(Y), 2, dtype=torch.bool, device=DEV))
        train_bl(q, old, cur, mem, 20, 5e-4, g, kd=args.kd)
        res['PL'] = evaluate(q)
    return res


# ---------------------------------------------------------------- 我们的方法
def run_ours(data, task, sched, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNetSS('av').to(DEV)
    mem = None
    for ph in range(N_PHASE):
        t = task[ph]
        a = torch.where(t['m'][:, :1], norm('a', t['a']), torch.zeros_like(t['a']))
        v = torch.where(t['m'][:, 1:], norm('v', t['v']), torch.zeros_like(t['v']))
        cur = dict(a=a, v=v, y=t['y'], m=t['m'])
        if mem is None:
            train_masked(model, cur, None, args.epochs, args.lr, args, g)
        else:
            train_kd(model, copy.deepcopy(model).eval(), cur, mem, args.epochs, args.lr, args, g, kd=args.kd)
        mem = cat_mem(mem, new_mem(cur, args.mem, g))
    model.eval()
    aff = [p for p in range(N_PHASE) if sched[p] != 'av']
    base = {'T1': {}, 'T2': {}}
    with torch.no_grad():
        for ph in range(N_PHASE):
            te = data[ph]['test']
            out = model(norm('a', te['a']), norm('v', te['v']))
            head = 'av' if sched[ph] == 'av' else sched[ph]
            base['T1'][ph] = base['T2'][ph] = acc(out[head], te['y'])
    res = {'MA': base}
    cfg = dict(I.BASE, soft=1, aug=1, da=1, bi=1)
    for rho in args.rhos:
        r = {'T1': dict(base['T1']), 'T2': dict(base['T2'])}
        for k in aff:
            dep = pool(task, k, rho, seed, norm)
            prior = torch.bincount(task[k]['y'], minlength=C).float().to(DEV)
            sp = I.fit(model, dep, sched[k], prior / prior.sum(), cfg, torch.Generator().manual_seed(seed * 1000 + k))
            te = data[k]['test']
            p = I.probs4(model, sp, norm('a', te['a']), norm('v', te['v']))
            r['T1'][k] = acc(p['late'], te['y'])
            r['T2'][k] = acc(p['avail'], te['y'])
            del sp
        res[f'ours_r{rho:g}'] = r
    return res


# ---------------------------------------------------------------- 主程序
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='0.3,0.5,0.7,0.9,1.0')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--u', type=float, default=0.5, help='受影响物种 train 中划给"修好后无标签"的比例')
    pa.add_argument('--rhos', default='0.1,0.3,1.0')
    pa.add_argument('--methods', default='single,upper,blank,gen,MMIN,ShaSpec,MAP,ours')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'bench.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              rhos=list(map(float, a0.rhos.split(','))))
    data = load_all()
    methods = a0.methods.split(',')
    res = json.load(open(a0.out)) if os.path.exists(a0.out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                key = f'{sc}/eta{eta:g}/{seed}'
                if key in res:
                    continue
                sched = schedule(sc, seed)
                task = make_task(data, sched, eta, a0.u, seed)
                r = {'sched': sched}
                if 'single' in methods:
                    r['single_a'] = run_single(data, task, sched, 'a', seed, args)
                    r['single_v'] = run_single(data, task, sched, 'v', seed, args)
                if 'upper' in methods:
                    r['upper'] = run_upper(data, task, sched, seed, args)
                for mth in ['blank', 'gen']:
                    if mth in methods:
                        r[mth] = run_fill(data, task, sched, mth, seed, args)
                for mth in ['MMIN', 'ShaSpec', 'MAP']:
                    if mth in methods:
                        o = run_published(data, task, sched, mth, seed, args)
                        r[mth] = o['base']
                        if 'PL' in o:
                            r[mth + '+PL'] = o['PL']
                if 'ours' in methods:
                    r.update(run_ours(data, task, sched, seed, args))
                res[key] = r
                torch.cuda.empty_cache()
                json.dump(res, open(a0.out, 'w'))
                print(f'done {key}', flush=True)


if __name__ == '__main__':
    main()
