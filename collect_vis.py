"""
为可视化收集数据（paper 时间表，η = 1.0，3 seed）：
  1) 受影响鱼种测试集上的预测：单模态（同条件 + 物种适配）、最好的对比方法（ShaSpec+PL，同样物种适配）、我们
     → 混淆矩阵
  2) 补回分支（视频，物种 1）在补学前（共享分支）与补学后（学生）的测试特征 + 标签 → t-SNE
  3) 逐阶段评估：每学完一个鱼种，在已学鱼种上的准确率（共享网络；受影响鱼种在修复后才补学，故阶段曲线记录共享网络，
     并在最后一阶段额外记录 修复后 的结果）
"""
import os
import argparse
import copy
import json

import numpy as np
import torch

from framework import DEV, N_PHASE, FusionNet, Norm, load_all
from common import C
import bench as B
import bench2 as B2
import theory as TH
from s2_missing import schedule
from s3_cot import train_kd
from s3_ours import train as train_masked
from s7_light import FusionNetSS
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'vis_collect.pt'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop', use_lab=1, plain=1, tau_o='1',
                              rhos=[1.0])
    data = load_all()
    out = {}
    for seed in map(int, a0.seeds.split(',')):
        sched = schedule('paper', seed)
        task = B.make_task(data, sched, 1.0, 0.5, seed)
        aff = [p for p in range(N_PHASE) if sched[p] != 'av']
        r = {'sched': sched, 'pred': {}, 'feat': {}, 'stage': []}
        # ---------- 共享网络（逐阶段评估）----------
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        norm = Norm(data)
        model = FusionNetSS('av').to(DEV)
        mem = None
        for ph in range(N_PHASE):
            t = task[ph]
            a = torch.where(t['m'][:, :1], norm('a', t['a']), torch.zeros_like(t['a']))
            v = torch.where(t['m'][:, 1:], norm('v', t['v']), torch.zeros_like(t['v']))
            cur = dict(a=a, v=v, y=t['y'], m=t['m'], ph=torch.full((len(t['y']),), ph, device=DEV))
            if mem is None:
                train_masked(model, {k: cur[k] for k in ['a', 'v', 'y', 'm']}, None, args.epochs, args.lr, args, g)
            else:
                train_kd(model, copy.deepcopy(model).eval(), {k: cur[k] for k in ['a', 'v', 'y', 'm']},
                         {k: mem[k] for k in ['a', 'v', 'y', 'm']}, args.epochs, args.lr, args, g, kd=args.kd)
            mem = B.cat_mem(mem, B.new_mem(cur, args.mem, g))
            model.eval()
            accs = {}
            with torch.no_grad():
                for q in range(ph + 1):
                    te = data[q]['test']
                    o_ = model(norm('a', te['a']), norm('v', te['v']))
                    accs[q] = (o_['av' if sched[q] == 'av' else sched[q]].argmax(1) == te['y']).float().mean().item() * 100
            r['stage'].append(accs)
        # ---------- 我们（修复后）：专家 + 学生 + 乘积融合 ----------
        for k in aff:
            s, o = sched[k], OTHER[sched[k]]
            t = task[k]
            keep = t['m'][:, 0 if s == 'a' else 1]
            te, va = data[k]['test'], data[k]['val']
            expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                        norm(s, t[s][keep]), t['y'][keep])
            dep = B.pool(task, k, 1.0, seed, norm)
            with torch.no_grad():
                zs_val, zs_U, zs_te = expert(norm(s, va[s])), expert(dep[s]), expert(norm(s, te[s]))
            tau = TH.fit_temperature_nll(zs_val, va['y'])
            cf = TH.CrossFit(model, o, dep[o], zs_U.argmax(1), torch.eye(C, device=DEV), args, g)
            pi = torch.bincount(t['y'], minlength=C).float()
            pi = pi / pi.sum()
            with torch.no_grad():
                po = cf.predict(norm(o, te[o])).softmax(1)
                pred = ((zs_te / tau).softmax(1) * po / pi[None]).argmax(1)
                f_before = model.f[o](norm(o, te[o]))
                f_after = torch.stack([m.f(norm(o, te[o])) for m in cf.models]).mean(0)
            r['pred'][k] = {'ours': pred.cpu(), 'expert': zs_te.argmax(1).cpu(), 'y': te['y'].cpu()}
            r['feat'][k] = {'before': f_before.cpu(), 'after': f_after.cpu(), 'y': te['y'].cpu(), 'mod': o}
        out[seed] = r
        torch.save(out, a0.out)
        print(f'done seed {seed}', flush=True)


if __name__ == '__main__':
    main()
