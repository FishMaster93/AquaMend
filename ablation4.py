"""
确认实验：新三模块（S 物种专属适配、R 跨模态伪标签补学、P 贝叶斯乘积融合）的组合消融。
  S ✓：老师 = 用坏时标签微调的可用模态专家；S ✗：老师 = 共享网络的可用模态头
  R ✓：补回分支用修好后无标签数据的伪标签训练（+ 坏时两路完整样本）；R ✗：只用可用模态
  P ✓：p_s·p_o/π；P ✗：两路平均（只在 R ✓ 时有意义）
组合：A=S0R0  B=S1R0  C=S0R1P0  D=S0R1P1  E=S1R1P0  F=S1R1P1
η = 1.0 / 0.9，两个时间表，3 seed。
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy import stats

from framework import DEV, N_PHASE, load_all
from common import C
import bench as B
import theory as TH
from s2_missing import schedule
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}
COMBOS = {'A': 'S✗ R✗', 'B': 'S✓ R✗', 'C': 'S✗ R✓ P✗', 'D': 'S✗ R✓ P✓', 'E': 'S✓ R✓ P✗', 'F': 'S✓ R✓ P✓'}


def acc(z, y):
    return 100 * (z.argmax(1) == y).float().mean().item()


def run_species(model, norm, g, data, task, sched, k, seed, args):
    s, o = sched[k], OTHER[sched[k]]
    t = task[k]
    keep = t['m'][:, 0 if s == 'a' else 1]
    dep = B.pool(task, k, 1.0, seed, norm)
    va, te = data[k]['val'], data[k]['test']
    pi = torch.bincount(t['y'], minlength=C).float()
    pi = pi / pi.sum()
    full = t['m'].all(1)
    xl, yl = (norm(o, t[o][full]), t['y'][full]) if full.any() else (None, None)
    xs_te, xo_te = norm(s, te[s]), norm(o, te[o])
    eye = torch.eye(C, device=DEV)
    out = {}
    expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                norm(s, t[s][keep]), t['y'][keep])
    shared = TH.Student(model, s).to(DEV).eval()     # 未微调的共享可用模态分支 + 头
    for tag, teacher in [('0', shared), ('1', expert)]:
        with torch.no_grad():
            zs_val, zs_U, zs_te = teacher(norm(s, va[s])), teacher(dep[s]), teacher(xs_te)
        tau_s = TH.fit_temperature_nll(zs_val, va['y'])
        out['A' if tag == '0' else 'B'] = acc(zs_te, te['y'])
        cf = TH.CrossFit(model, o, dep[o], zs_U.argmax(1), eye, args, g, x_lab=xl, y_lab=yl)
        with torch.no_grad():
            po = cf.predict(xo_te).softmax(1)
        out['C' if tag == '0' else 'E'] = acc((zs_te.softmax(1) + po) / 2, te['y'])
        out['D' if tag == '0' else 'F'] = acc((zs_te / tau_s).softmax(1) * po / pi[None], te['y'])
        del cf
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.9')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'ablation4.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop')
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
                res[key] = {'sched': sched, 'per': {k: run_species(model, norm, g, data, task, sched, k, seed, args)
                                                    for k in range(N_PHASE) if sched[k] != 'av'}}
                json.dump(res, open(a0.out, 'w'), indent=1)
                torch.cuda.empty_cache()
                print(f'done {key}', flush=True)
    NT = {p: len(data[p]['test']['y']) for p in range(N_PHASE)}
    print('\n确认实验（受影响鱼种修好后的准确率）')
    for eta in ['1', '0.9']:
        for sel in ['all', 'a', 'v']:
            rows = [(d, NT[int(p)]) for kk, x in res.items() if f'eta{eta}/' in kk for p, d in x['per'].items()
                    if sel == 'all' or x['sched'][int(p)] == sel]
            if not rows:
                continue
            m = {c: sum(d[c] * n for d, n in rows) / sum(n for _, n in rows) for c in COMBOS}
            name = {'all': '全部', 'a': '只剩声音', 'v': '只剩画面'}[sel]
            print(f'  η={eta:3s} {name:6s}({len(rows):2d}) ' + ' | '.join(f'{c}[{COMBOS[c]}] {m[c]:.2f}' for c in COMBOS))
    print('\n每个模块在不同组合下的配对提升（32 个实例）')
    allrows = [d for x in res.values() for d in x['per'].values()]
    for name, pairs in [('S 物种专属适配', [('A', 'B'), ('C', 'E'), ('D', 'F')]),
                        ('R 跨模态补学', [('A', 'D'), ('B', 'F'), ('A', 'C'), ('B', 'E')]),
                        ('P 乘积融合', [('C', 'D'), ('E', 'F')])]:
        for lo, hi in pairs:
            dd = np.array([d[hi] - d[lo] for d in allrows])
            print(f'  {name}: {lo}[{COMBOS[lo]}] → {hi}[{COMBOS[hi]}]  平均 {dd.mean():+.2f}，为正 {int((dd > 0).sum())}/{len(dd)}，'
                  f'p={stats.ttest_1samp(dd, 0).pvalue:.2g}')


if __name__ == '__main__':
    main()
