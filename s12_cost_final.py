"""
最终方法的部署成本（GPU 空闲时运行）。编码器（S3D、CNN14-MV2）所有方法共用，数字取自 results/encoder_cost.json。
  参数：共享网络；每个受影响鱼种 = 可用模态专家 + 补回分支学生 ×2（交叉拟合，推理取平均）；也报只保留 1 个学生的部署版
  时间：持续学习 7 个鱼种；修好后：专家训练 + 学生训练（交叉拟合）
  推理延迟：完整鱼种（共享融合头）/ 受影响鱼种（专家 + 学生 + 乘积融合），GPU bs1 / bs256，CPU bs1
"""
import os
import argparse
import copy
import json
import time

import torch

from framework import DEV, N_PHASE, load_all
from common import C
import bench as B
import theory as TH
from s2_missing import schedule
from paths import RESULTS  # noqa: E402


def nparam(m):
    return sum(p.numel() for p in m.parameters())


def lat(fn, n=200, warm=20, cuda=True):
    for _ in range(warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def main():
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop')
    data = load_all()
    enc = json.load(open(os.path.join(RESULTS, 'encoder_cost.json')))
    sched = schedule('paper', 42)
    task = B.make_task(data, sched, 1.0, 0.5, 42)
    torch.cuda.synchronize(); t0 = time.time()
    model, mem, norm, g = TH.build_shared(data, task, 42, args)
    torch.cuda.synchronize()
    out = {'encoders': {k: enc[k] for k in ['params_M', 'GFLOPs_per_clip', 'latency']},
           'cl_train_s_7_species': time.time() - t0, 'recovery': {}}
    k, s, o = 1, 'a', 'v'
    t = task[k]
    keep = t['m'][:, 0]
    torch.cuda.synchronize(); t1 = time.time()
    expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g, norm(s, t[s][keep]), t['y'][keep])
    torch.cuda.synchronize(); t2 = time.time()
    dep = B.pool(task, k, 1.0, 42, norm)
    with torch.no_grad():
        yh = expert(dep[s]).argmax(1)
    cf = TH.CrossFit(model, o, dep[o], yh, torch.eye(C, device=DEV), args, g)
    torch.cuda.synchronize(); t3 = time.time()
    out['recovery'] = dict(expert_train_s=t2 - t1, student_train_s_2fold=t3 - t2, n_labeled=int(keep.sum()), n_unlabeled=len(yh))
    out['params'] = dict(shared_net=nparam(model), expert=nparam(expert), student_each=nparam(cf.models[0]),
                         per_affected_species_2students=nparam(expert) + 2 * nparam(cf.models[0]),
                         per_affected_species_1student=nparam(expert) + nparam(cf.models[0]))
    out['storage_MB'] = dict(shared_net=4 * nparam(model) / 1e6,
                             per_affected_species_2students=4 * out['params']['per_affected_species_2students'] / 1e6,
                             replay_memory=len(mem['y']) * (2 * 1024 * 4 + 8 + 2) / 1e6)
    pi = torch.bincount(t['y'], minlength=C).float()
    pi = pi / pi.sum()
    te = data[k]['test']
    a1, v1 = norm('a', te['a'][:1]), norm('v', te['v'][:1])
    aB, vB = norm('a', te['a'][:256]), norm('v', te['v'][:256])
    model.eval()

    def recov(a, v, models):
        with torch.no_grad():
            ps = expert(a).softmax(1)
            po = torch.stack([m(v) for m in models]).mean(0).softmax(1)
            return ps * po / pi[None]
    with torch.no_grad():
        L = {}
        L['complete_gpu_bs1_ms'] = lat(lambda: model(a1, v1))
        L['affected_gpu_bs1_ms'] = lat(lambda: recov(a1, v1, cf.models))
        L['complete_gpu_bs256_ms_per_sample'] = lat(lambda: model(aB, vB)) / 256
        L['affected_gpu_bs256_ms_per_sample'] = lat(lambda: recov(aB, vB, cf.models)) / 256
        mc, ec, sc = copy.deepcopy(model).cpu(), copy.deepcopy(expert).cpu(), [copy.deepcopy(m).cpu() for m in cf.models]
        a1c, v1c, pic = a1.cpu(), v1.cpu(), pi.cpu()

        def recov_cpu():
            ps = ec(a1c).softmax(1)
            po = torch.stack([m(v1c) for m in sc]).mean(0).softmax(1)
            return ps * po / pic[None]
        L['complete_cpu_bs1_ms'] = lat(lambda: mc(a1c, v1c), cuda=False)
        L['affected_cpu_bs1_ms'] = lat(recov_cpu, cuda=False)
    out['head_latency'] = L
    json.dump(out, open(os.path.join(RESULTS, 'cost_final.json'), 'w'), indent=2)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
