"""
敏感性分析（5.2.4）：学生输入噪声 σ 与有标签完整样本权重 w。
固定其余设置（最终方法：物种专家老师、普通伪标签、2 折交叉拟合、校准乘积融合、ρ=100%）。
  σ ∈ {0, 0.1, 0.3, 0.5}（w = prop）
  w ∈ {0, prop, 1}（σ = 0.3；w 只在 η<1 时有意义，η=1 没有两路完整的有标签样本）
η = 1.0 / 0.5，两个时间表，3 seed。指标：受影响鱼种修好后（T1）准确率，同时记录学生折外伪标签准确率。
"""
import argparse
import json
import os

import numpy as np
import torch

from framework import DEV, N_PHASE, load_all
from common import C
import bench as B
import theory as TH
from s2_missing import schedule
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}
CONFIGS = {'s0': (0.0, 'prop'), 's0.1': (0.1, 'prop'), 's0.3': (0.3, 'prop'), 's0.5': (0.5, 'prop'),
           'w0': (0.3, 'zero'), 'w1': (0.3, 'one')}


def acc(z, y):
    return 100 * (z.argmax(1) == y).float().mean().item()


def run_species(model, norm, g, data, task, sched, k, seed, args, eta):
    s, o = sched[k], OTHER[sched[k]]
    t = task[k]
    keep = t['m'][:, 0 if s == 'a' else 1]
    dep = B.pool(task, k, 1.0, seed, norm)
    va, te = data[k]['val'], data[k]['test']
    pi = torch.bincount(t['y'], minlength=C).float()
    pi = pi / pi.sum()
    full = t['m'].all(1)
    expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                norm(s, t[s][keep]), t['y'][keep])
    with torch.no_grad():
        zs_val, zs_U, zs_te = expert(norm(s, va[s])), expert(dep[s]), expert(norm(s, te[s]))
    tau = TH.fit_temperature_nll(zs_val, va['y'])
    yh = zs_U.argmax(1)
    ps = (zs_te / tau).softmax(1)
    out = {'expert_only': acc(ps, te['y']), 'teacher_U': acc(zs_U, dep['y_true'])}
    for name, (sigma, w) in CONFIGS.items():
        if name.startswith('w') and eta >= 1.0:
            continue
        a = argparse.Namespace(**vars(args))
        a.sigma, a.lab_w = sigma, ('prop' if w == 'zero' else w)
        use = w != 'zero' and full.any()
        xl, yl = (norm(o, t[o][full]), t['y'][full]) if use else (None, None)
        cf = TH.CrossFit(model, o, dep[o], yh, torch.eye(C, device=DEV), a, g, x_lab=xl, y_lab=yl)
        with torch.no_grad():
            zo = cf.predict(norm(o, te[o]))
        out[name] = acc(ps * zo.softmax(1) / pi[None], te['y'])
        out[name + '_stu'] = acc(cf.oof, dep['y_true'])
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'sens.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop', sigma=0.3)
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
                res[key] = {'sched': sched, 'per': {k: run_species(model, norm, g, data, task, sched, k, seed, args, eta)
                                                    for k in range(N_PHASE) if sched[k] != 'av'}}
                json.dump(res, open(a0.out, 'w'), indent=1)
                torch.cuda.empty_cache()
                print(f'done {key}', flush=True)


if __name__ == '__main__':
    main()
