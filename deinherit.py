"""
B 方向：去继承的跨模态补学（样本级前向修正 + 从完整鱼种迁移的难度模型）。

问题：两模态共享"难度因素"，老师 s 的错误集中在补回模态 o 也难判断的样本上，
      噪声是样本级的 P(ŷ | y, x_o) = T(x_o)[y, ŷ]；类别级 T 低估难样本上的出错概率 → 学生继承老师错误。
修正：L = −log Σ_y p_θ(y|x_o) · T_i[y, ŷ_i]（样本级前向修正，T_i 已知时与真实后验一致）。
T_i 的构造（不需要受影响鱼种的两路标签）：
  1) 难度模型：在完整鱼种的验证集（两路完整、有标签、未参与训练）上，用 o 侧共享特征 z = f_o(x_o)
     拟合 P(老师错 | z) = σ(a + bᵀz)（L2 逻辑回归）；u(x_o) = bᵀz。老师 = 共享网络的 s 头。
  2) 受影响鱼种：类别级出错率 ε_y = 1 − T_s[y,y]（坏时可用模态验证集）；
     样本出错率 ε_{i,y} = σ(c_y + γ·u_i)，c_y 使 U 上平均等于 ε_y；γ = 1（直接沿用迁移来的斜率）。
  3) T_i[y,y] = 1 − ε_{i,y}；非对角按 T_s 第 y 行的非对角比例分配 ε_{i,y}。
比较：noise='class'（原方法）vs 'inst'（去继承）；指标：学生折外准确率、继承度（同时出错率 / 独立预测）、融合准确率。
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from framework import DEV, N_PHASE, load_all
from common import C
import bench as B
import theory as TH
from s2_missing import schedule
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}


def acc(z, y):
    return 100 * (z.argmax(1) == y).float().mean().item()


# ------------------------------------------------------------------ 难度模型（完整鱼种验证集）
def fit_difficulty(model, data, norm, sched, s, l2=1e-2, steps=500):
    o = OTHER[s]
    Z, W = [], []
    with torch.no_grad():
        for ph in range(N_PHASE):
            if sched[ph] != 'av':
                continue
            va = data[ph]['val']
            model.eval()
            zt = model.h[s](model.f[s](norm(s, va[s])))
            Z.append(model.f[o](norm(o, va[o])))
            W.append((zt.argmax(1) != va['y']).float())
    Z, W = torch.cat(Z), torch.cat(W)
    mu, sd = Z.mean(0, keepdim=True), Z.std(0, keepdim=True).clamp_min(1e-6)
    Zs = (Z - mu) / sd
    wgt = torch.zeros(Zs.shape[1], device=DEV, requires_grad=True)
    bias = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([wgt, bias], max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Zs @ wgt + bias, W) + l2 * (wgt ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    wgt, bias = wgt.detach(), bias.detach()
    with torch.no_grad():
        u = Zs @ wgt
        auc_num = ((u[W == 1][:, None] > u[W == 0][None]).float().mean().item()) if W.sum() > 0 else float('nan')

    def score(x_o):
        with torch.no_grad():
            model.eval()
            return ((model.f[o](x_o) - mu) / sd) @ wgt
    return score, dict(auc=auc_num, err_rate=float(W.mean()), n=len(W))


def inst_T(Ts, u):
    """Ts: (C,C) 类别级；u: (n,) 难度分数 → (n,C,C) 样本级转移矩阵。"""
    n = len(u)
    eps = (1 - Ts.diag()).clamp(1e-4, 1 - 1e-4)           # (C,)
    T = torch.zeros(n, C, C, device=DEV)
    off = Ts.clone()
    off.fill_diagonal_(0)
    off = off / off.sum(1, keepdim=True).clamp_min(1e-8)   # 非对角分配比例
    for y in range(C):
        # 解 c_y：mean σ(c + u) = eps_y（二分）
        lo, hi = -20.0, 20.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if torch.sigmoid(mid + u).mean() > eps[y]:
                hi = mid
            else:
                lo = mid
        e = torch.sigmoid((lo + hi) / 2 + u)               # (n,)
        T[:, y, :] = e[:, None] * off[y][None]
        T[:, y, y] = 1 - e
    return T


def train_student(model, o, x, yh, T, args, g, x_lab=None, y_lab=None):
    """T: (C,C) 或 (n,C,C)。"""
    stu = TH.Student(model, o).to(DEV)
    opt = torch.optim.AdamW(stu.parameters(), lr=args.st_lr, weight_decay=1e-4)
    n, bs = len(x), 256
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.st_epochs * ((n + bs - 1) // bs))
    for _ in range(args.st_epochs):
        stu.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            xb = x[b]
            if args.aug:
                xb = (xb + torch.randn(xb.shape, generator=g).to(DEV) * 0.3) * \
                    ((torch.rand(xb.shape, generator=g).to(DEV) > 0.2).float() / 0.8)
            p = stu(xb).softmax(1)
            q = (p @ T) if T.dim() == 2 else torch.bmm(p[:, None], T[b]).squeeze(1)
            loss = F.nll_loss(q.clamp_min(1e-8).log(), yh[b])
            if x_lab is not None:
                r = torch.randint(len(y_lab), (len(b),), generator=g).to(DEV)
                loss = loss + min(1.0, len(y_lab) / n) * F.cross_entropy(stu(x_lab[r]), y_lab[r])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    stu.eval()
    return stu


def crossfit(model, o, x, yh, T, args, g, x_lab, y_lab, K=2):
    n = len(x)
    fold = torch.randperm(n, generator=g).to(DEV) % K
    oof = torch.zeros(n, C, device=DEV)
    ms = []
    for f in range(K):
        tr = fold != f
        Tf = T if T.dim() == 2 else T[tr]
        m = train_student(model, o, x[tr], yh[tr], Tf, args, g, x_lab, y_lab)
        with torch.no_grad():
            oof[fold == f] = m(x[fold == f])
        ms.append(m)
    return oof, ms


def run(data, task, sched, seed, args):
    model, mem, norm, g = TH.build_shared(data, task, seed, args)
    aff = [p for p in range(N_PHASE) if sched[p] != 'av']
    out = {}
    for k in aff:
        s, o = sched[k], OTHER[sched[k]]
        t = task[k]
        keep = t['m'][:, 0 if s == 'a' else 1]
        expert = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                    norm(s, t[s][keep]), t['y'][keep])
        dep = B.pool(task, k, 1.0, seed, norm)
        va, te = data[k]['val'], data[k]['test']
        pi = torch.bincount(t['y'], minlength=C).float()
        pi = pi / pi.sum()
        full = t['m'].all(1)
        xo_lab = norm(o, t[o][full]) if full.any() else None
        yo_lab = t['y'][full] if full.any() else None
        with torch.no_grad():
            zs_val, zs_U, zs_te = expert(norm(s, va[s])), expert(dep[s]), expert(norm(s, te[s]))
        Ts = TH.conf_matrix(va['y'], zs_val.argmax(1))
        tau_s = TH.fit_temperature_nll(zs_val, va['y'])
        yh = zs_U.argmax(1)
        score, dstat = fit_difficulty(model, data, norm, sched, s)
        u = score(dep[o])
        r = {'expert': acc(zs_te, te['y']), 'teacher_U': acc(zs_U, dep['y_true']), 'difficulty': dstat}
        for mode in ['class', 'inst', 'oracle']:
            if mode == 'oracle':   # 对照：学生用修好后数据的真实标签训练（结构性相关的底线）
                T, ylab = torch.eye(C, device=DEV), dep['y_true']
            else:
                T, ylab = (Ts if mode == 'class' else inst_T(Ts, args.gamma * u)), yh
            oof, ms = crossfit(model, o, dep[o], ylab, T, args, g, xo_lab, yo_lab)
            with torch.no_grad():
                zo_te = torch.stack([m(norm(o, te[o])) for m in ms]).mean(0)
            q = (zs_te / tau_s).softmax(1) * zo_te.softmax(1) / pi[None]
            yt = dep['y_true']
            tw, sw = (yh != yt).float(), (oof.argmax(1) != yt).float()
            both = (tw * sw).mean().item()
            indep = sum(float(((yt == c).float().mean()) * tw[yt == c].mean() * sw[yt == c].mean()) for c in range(C) if (yt == c).any())
            r[mode] = dict(student_oof=acc(oof, yt), both_wrong=100 * both, both_wrong_indep=100 * indep,
                           copy_rate=100 * float((oof.argmax(1) == yh)[yh != yt].float().mean()),  # 老师错时学生照抄的比例
                           fused=acc(q, te['y']), student_test=acc(zo_te, te['y']))
        out[k] = r
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.9')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--gamma', type=float, default=1.0)
    pa.add_argument('--out', default=os.path.join(RESULTS, 'deinherit.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              st_epochs=50, st_lr=5e-4, aug=1, lab_w='prop', gamma=a0.gamma)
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
                res[key] = dict(sched=sched, per=run(data, task, sched, seed, args))
                json.dump(res, open(a0.out, 'w'), indent=1)
                torch.cuda.empty_cache()
                print(f'done {key}', flush=True)
    # 汇总
    rows = {'a': [], 'v': []}
    for key, r in res.items():
        for p, d in r['per'].items():
            rows[r['sched'][int(p)]].append(d)
    for s, ds in rows.items():
        if not ds:
            continue
        print(f'\n只剩{"声音" if s == "a" else "画面"}（{len(ds)} 个实例）：专家 {np.mean([d["expert"] for d in ds]):.2f}，'
              f'难度模型 AUC {np.mean([d["difficulty"]["auc"] for d in ds]):.3f}')
        for mode in ['class', 'inst', 'oracle']:
            m = {k: np.mean([d[mode][k] for d in ds]) for k in ds[0][mode]}
            print(f'  {mode:5s} 学生折外 {m["student_oof"]:.2f} | 学生测试 {m["student_test"]:.2f} | 融合 {m["fused"]:.2f} | '
                  f'同时出错 {m["both_wrong"]:.2f}%（独立 {m["both_wrong_indep"]:.2f}%）| 照抄老师错误 {m["copy_rate"]:.1f}%')


if __name__ == '__main__':
    main()
