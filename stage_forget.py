"""
逐阶段评估（paper 时间表，η = 1.0，3 seed）：每学完一个鱼种，在已学鱼种测试集上的准确率（按样本数加权）。
学习过程中受影响鱼种的传感器仍坏：测试时同样缺那一路（各方法用自己的缺失处理）；完整鱼种两路齐全。
  upper   : 从不缺失（L 两路完整）
  blank   : 缺失送空白特征
  gen     : 缺失送跨模态生成特征
  MMIN / ShaSpec / MAP : 按样本掩码
  ours    : 模态感知共享网络（受影响鱼种用可用模态头）
修好后的点由 bench2.json / bench2_ours_final.json 给出（所有鱼种两路齐全）。
"""
import argparse
import copy
import json
import os

import numpy as np
import torch

from framework import DEV, N_PHASE, FusionNet, Norm, load_all, train_phase
from common import blank_like
import bench as B
from s2_missing import Filler, schedule
from s3_cot import train_kd
from s3_ours import train as train_masked
from s5_baselines import METHODS
from s5_baselines import train as train_bl
from s7_light import FusionNetSS
from paths import RESULTS  # noqa: E402


def acc(z, y):
    return (z.argmax(1) == y).float().sum().item(), len(y)


def seen_acc(fn, data, ph):
    c = n = 0
    for q in range(ph + 1):
        cc, nn = fn(q)
        c += cc; n += nn
    return 100 * c / n


def run(data, task, sched, meth, seed, args):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    curve, mat = [], []
    mem = None
    if meth == 'ours':
        model = FusionNetSS('av').to(DEV)
    elif meth in METHODS:
        model = METHODS[meth]().to(DEV)
    else:
        model = FusionNet('av').to(DEV)
    fl = Filler(meth) if meth in ('blank', 'gen') else None
    for ph in range(N_PHASE):
        t = task[ph]
        if meth == 'upper':
            cur = dict(a=norm('a', t['a_full']), v=norm('v', t['v_full']), y=t['y'])
            old = copy.deepcopy(model).eval() if mem is not None else None
            train_phase(model, cur, mem, args, g, old)
        elif meth in ('blank', 'gen'):
            a, v, m = t['a'].clone(), t['v'].clone(), t['m']
            if m.all(1).any():
                fl.see_complete(a[m.all(1)], v[m.all(1)])
            if meth == 'gen' and fl.n > 0:
                if (~m[:, 1]).any():
                    v[~m[:, 1]] = fl.fill('v', a[~m[:, 1]])
                if (~m[:, 0]).any():
                    a[~m[:, 0]] = fl.fill('a', v[~m[:, 0]])
            cur = dict(a=norm('a', a), v=norm('v', v), y=t['y'])
            old = copy.deepcopy(model).eval() if mem is not None else None
            train_phase(model, cur, mem, args, g, old)
        elif meth in METHODS:
            cur = dict(a=norm('a', t['a']), v=norm('v', t['v']), y=t['y'], m=t['m'])
            old = copy.deepcopy(model).eval() if mem is not None else None
            train_bl(model, old, cur, mem, args.epochs, args.lr, g, kd=args.kd)
        else:  # ours
            a = torch.where(t['m'][:, :1], norm('a', t['a']), torch.zeros_like(t['a']))
            v = torch.where(t['m'][:, 1:], norm('v', t['v']), torch.zeros_like(t['v']))
            cur = dict(a=a, v=v, y=t['y'], m=t['m'])
            if mem is None:
                train_masked(model, cur, None, args.epochs, args.lr, args, g)
            else:
                train_kd(model, copy.deepcopy(model).eval(), cur, mem, args.epochs, args.lr, args, g, kd=args.kd)
        mem = B.cat_mem(mem, B.new_mem(cur, args.mem, g))
        model.eval()

        def ev(q):
            proto = 'T1' if meth == 'upper' else 'T2'
            a, v, m, y = B.test_inputs(data, q, sched, proto)
            with torch.no_grad():
                if meth == 'gen' and sched[q] != 'av':
                    if sched[q] == 'a':
                        v = fl.fill('v', a)
                    else:
                        a = fl.fill('a', v)
                if meth in METHODS:
                    return acc(model(norm('a', a), norm('v', v), m), y)
                out = model(norm('a', a), norm('v', v))
                head = 'av' if (meth != 'ours' or sched[q] == 'av') else sched[q]
                return acc(out[head], y)
        curve.append(seen_acc(ev, data, ph))
        row = []
        for q in range(ph + 1):
            cc, nn = ev(q)
            row.append(100 * cc / nn)
        mat.append(row)
    return curve, mat


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.5')
    pa.add_argument('--methods', default='upper,blank,gen,MMIN,ShaSpec,MAP,ours')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'stage_matrix.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0)
    data = load_all()
    res = json.load(open(a0.out)) if os.path.exists(a0.out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                sched = schedule(sc, seed)
                task = B.make_task(data, sched, eta, 0.5, seed)
                for meth in a0.methods.split(','):
                    key = f'{sc}/eta{eta:g}/{seed}/{meth}'
                    if key in res:
                        continue
                    curve, mat = run(data, task, sched, meth, seed, args)
                    res[key] = dict(sched=sched, curve=curve, mat=mat)
                    torch.cuda.empty_cache()
                    json.dump(res, open(a0.out, 'w'))
                    print(f'done {key} {np.round(curve, 1).tolist()}', flush=True)


if __name__ == '__main__':
    main()
