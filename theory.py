"""
文章 A 理论版方法（点 2 + 点 3），复用 bench.py 的数据划分与评测。

记受影响物种 k：可用模态 s（老师），缺失后恢复的模态 o（学生）。共享网络 = 模态感知学习（同 bench.run_ours，之后冻结）。

点 2  噪声转移修正的跨模态补学
  条件独立 a ⊥ v | y 下，老师伪标签 ŷ = argmax h_s(x_s) 对学生 o 是类条件噪声：P(ŷ | y, x_o) = T_s[y, ŷ]。
  T_s 用物种 k 在"坏的时候"有标签的可用模态验证集估计（不需要两路完整的标签）。
  学生 = 物种专属的 f_o + h_o 副本，在全部无标签恢复数据 U 上最小化前向修正损失
      L = − log( [softmax(h_o(f_o(x_o))) · T_s]_ŷ )
  （Patrini et al. 2017：给定 T 时与干净标签风险的最优解一致）；可选输入噪声增强。
  可选 bi：学生训练后，再复制可用分支 f_s + h_s，用 坏时的真实标签（干净 CE）+ U 上学生伪标签（用估计的 T_o 前向修正）
  训练，实现双向互教。

点 3  记忆校准的矩估计 + 贝叶斯融合 + 安全门控
  M[i,j] = P(ŷ_s = i, ŷ_o = j) 在 U 上统计；条件独立下 M = T_sᵀ Π T_o  ⇒  T̂_o = (T_sᵀ Π)⁻¹ M。
  两路弱相关使 T̂_o 高估学生准确率；用回放池中完整物种（有标签、两路完整）构造 (估计, 真实) 对，
  拟合过机会水平的单参数校正：acc − 1/C = κ (acc_est − 1/C)，得到校正后的学生准确率 acc_o。
  学生温度 τ_o：使其在 U 上的平均最大概率 = acc_o（校准）；老师温度 τ_s 在可用模态验证集上按 NLL 选。
  融合：p(y | a, v) ∝ p_s(y) · p_o(y) / π(y)。
  门控：U 上 融合的平均最大概率 − 可用模态的平均最大概率 > δ 时启用融合，否则只用可用模态。
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from framework import DEV, N_PHASE, Norm, load_all
from common import C
from bench import COL, cat_mem, make_task, new_mem, pool
from s2_missing import schedule
from s3_cot import train_kd
from s3_ours import train as train_masked
from s7_light import FusionNetSS
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}


# ------------------------------------------------------------------ 共享网络（模态感知学习）
def build_shared(data, task, seed, args):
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
        mem = cat_mem(mem, new_mem(cur, args.mem, g))
    model.eval()
    return model, mem, norm, g


# ------------------------------------------------------------------ 工具
def conf_matrix(y, yh, smooth=1.0):
    T = torch.full((C, C), smooth / C, device=DEV)
    T.index_put_((y, yh), torch.ones(len(y), device=DEV), accumulate=True)
    return T / T.sum(1, keepdim=True)


def joint(ya, yb):
    M = torch.zeros(C, C, device=DEV)
    M.index_put_((ya, yb), torch.ones(len(ya), device=DEV), accumulate=True)
    return M / len(ya)


def moment_T(Ts, pi, M):
    To = torch.linalg.solve(Ts.T @ torch.diag(pi), M).clamp_min(0)
    return To / To.sum(1, keepdim=True).clamp_min(1e-8)


def fit_temperature_nll(logits, y):
    grid = torch.exp(torch.linspace(np.log(0.2), np.log(5.0), 60, device=DEV))
    nll = torch.stack([F.cross_entropy(logits / t, y) for t in grid])
    return float(grid[nll.argmin()])


def fit_temperature_conf(logits, target_acc):
    grid = torch.exp(torch.linspace(np.log(0.2), np.log(10.0), 80, device=DEV))
    conf = torch.stack([(logits / t).softmax(1).max(1).values.mean() for t in grid])
    return float(grid[(conf - target_acc).abs().argmin()])


@torch.no_grad()
def head_logits(model, mod, x):
    model.eval()
    return model.h[mod](model.f[mod](x))


# ------------------------------------------------------------------ 点 3：记忆校准
@torch.no_grad()
def memory_kappa(model, data, norm, sched, s):
    """完整物种的验证集（学习时两路完整、有标签，但未参与训练）：老师 = 共享 h_s，学生 = 共享 h_o。
    一半估 T_s，另一半统计 M 与真实准确率；拟合过机会水平的 acc−1/C = κ(acc_est−1/C)。"""
    o = OTHER[s]
    num = den = 0.0
    pairs = []
    for ph in range(N_PHASE):
        if sched[ph] != 'av':
            continue
        va = data[ph]['val']
        idx = torch.randperm(len(va['y']), generator=torch.Generator().manual_seed(ph)).to(DEV)
        half = len(idx) // 2
        A, B = idx[:half], idx[half:]
        zs = head_logits(model, s, norm(s, va[s]))
        zo = head_logits(model, o, norm(o, va[o]))
        Ts = conf_matrix(va['y'][A], zs[A].argmax(1))
        pi = torch.bincount(va['y'], minlength=C).float()
        pi = pi / pi.sum()
        To = moment_T(Ts, pi, joint(zs[B].argmax(1), zo[B].argmax(1)))
        est = float((pi * To.diag()).sum())
        true = float((zo[B].argmax(1) == va['y'][B]).float().mean())
        pairs.append((est, true))
        num += (est - 1 / C) * (true - 1 / C)
        den += (est - 1 / C) ** 2
    kappa = num / den if den > 0 else 1.0
    return float(np.clip(kappa, 0.5, 1.0)), pairs


# ------------------------------------------------------------------ 点 2：前向修正的学生
class Student(torch.nn.Module):
    def __init__(self, model, mod):
        super().__init__()
        self.f = copy.deepcopy(model.f[mod])
        self.h = copy.deepcopy(model.h[mod])

    def forward(self, x):
        return self.h(self.f(x))


def train_corrected(stu, x, yh, T, args, g, x_lab=None, y_lab=None):
    """前向修正：L = −log([softmax(z) T]_ŷ)；T=None 时不用伪标签；可选再加干净标签 CE（x_lab, y_lab）。"""
    opt = torch.optim.AdamW(stu.parameters(), lr=args.st_lr, weight_decay=1e-4)
    n = len(x) if x is not None else len(y_lab)
    bs = 256
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.st_epochs * ((n + bs - 1) // bs))
    for _ in range(args.st_epochs):
        stu.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = 0
            if x is not None:
                xb = x[b]
                if args.aug:
                    xb = (xb + torch.randn(xb.shape, generator=g).to(DEV) * getattr(args, "sigma", 0.3)) * \
                        ((torch.rand(xb.shape, generator=g).to(DEV) > 0.2).float() / 0.8)
                p = stu(xb).softmax(1) @ T
                loss = F.nll_loss(p.clamp_min(1e-8).log(), yh[b])
            if x_lab is not None:
                r = b if x is None else torch.randint(len(y_lab), (len(b),), generator=g).to(DEV)
                # 干净标签项的权重：prop = min(1, 有标签样本数 / 伪标签样本数)，避免少量完整样本被过度重复
                w_lab = min(1.0, len(y_lab) / n) if (x is not None and getattr(args, 'lab_w', 'one') == 'prop') else 1.0
                loss = loss + w_lab * F.cross_entropy(stu(x_lab[r]), y_lab[r])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    stu.eval()
    return stu


class CrossFit:
    """K 折交叉拟合：每个模型只在其他折上训练；oof = 折外 logits（用于矩估计/当老师），predict = 模型平均。"""

    def __init__(self, model, mod, x, yh, T, args, g, K=2, x_lab=None, y_lab=None):
        n = len(x)
        fold = torch.randperm(n, generator=g).to(DEV) % K
        self.models, self.oof = [], torch.zeros(n, C, device=DEV)
        for f in range(K):
            tr = fold != f
            m = train_corrected(Student(model, mod).to(DEV), x[tr], yh[tr], T, args, g, x_lab, y_lab)
            with torch.no_grad():
                self.oof[fold == f] = m(x[fold == f])
            self.models.append(m)

    @torch.no_grad()
    def predict(self, x):
        return torch.stack([m(x) for m in self.models]).mean(0)


def acc_pct(z, y):
    return 100 * (z.argmax(1) == y).float().mean().item()


# ------------------------------------------------------------------ 主流程
def run_theory(data, task, sched, seed, args):
    model, mem, norm, g = build_shared(data, task, seed, args)
    aff = [p for p in range(N_PHASE) if sched[p] != 'av']
    base = {}
    with torch.no_grad():
        for ph in range(N_PHASE):
            te = data[ph]['test']
            out = model(norm('a', te['a']), norm('v', te['v']))
            base[ph] = acc_pct(out['av' if sched[ph] == 'av' else sched[ph]], te['y'])
    res = {'MA': {'T1': dict(base), 'T2': dict(base)}}
    keys = ['th_fused', 'th_gate', 'th_fused_bi', 'th_gate_bi', 'sup_s', 'sup_s_fused']
    for rho in args.rhos:
        outs = {k: {'T1': dict(base), 'T2': dict(base)} for k in keys}
        diag = {}
        for k in aff:
            s, o = sched[k], OTHER[sched[k]]
            dep = pool(task, k, rho, seed, norm)
            xs, xo = dep[s], dep[o]
            va, te = data[k]['val'], data[k]['test']
            pi = torch.bincount(task[k]['y'], minlength=C).float()
            pi = pi / pi.sum()
            kappa, pairs = memory_kappa(model, data, norm, sched, s)
            lab_mask = task[k]['m'][:, 0 if s == 'a' else 1]
            x_lab, y_lab = norm(s, task[k][s][lab_mask]), task[k]['y'][lab_mask]

            def teacher_stats(zs_val):
                return conf_matrix(va['y'], zs_val.argmax(1)), fit_temperature_nll(zs_val, va['y'])

            def student_round(zs_U, Ts, tau_s, zs_te):
                """点 2 + 点 3：交叉拟合的前向修正学生；折外矩估计 + 记忆校准 → 学生温度；贝叶斯融合；门控。"""
                cf = CrossFit(model, o, xo, zs_U.argmax(1), Ts, args, g)
                To_hat = moment_T(Ts, pi, joint(zs_U.argmax(1), cf.oof.argmax(1)))
                est = float((pi * To_hat.diag()).sum())
                acc_o = 1 / C + kappa * (est - 1 / C)
                tau_o = fit_temperature_conf(cf.oof, acc_o)

                def fuse(zs, zo):
                    q = (zs / tau_s).softmax(1) * (zo / tau_o).softmax(1) / pi[None]
                    return q / q.sum(1, keepdim=True)
                gain = float(fuse(zs_U, cf.oof).max(1).values.mean() - (zs_U / tau_s).softmax(1).max(1).values.mean())
                zo_te = cf.predict(norm(o, te[o]))
                acc_f = acc_pct(fuse(zs_te, zo_te), te['y'])
                To_c = kappa * To_hat + (1 - kappa) / C
                return cf, To_c, dict(est=est, cal=acc_o, true_oof=acc_pct(cf.oof, dep['y_true']), tau_o=tau_o,
                                      gain=gain, fused=acc_f)

            # 第 1 轮：共享可用头当老师
            zs_val, zs_U, zs_te = (head_logits(model, s, norm(s, va[s])), head_logits(model, s, xs),
                                   head_logits(model, s, norm(s, te[s])))
            Ts, tau_s = teacher_stats(zs_val)
            cf1, To_c, d1 = student_round(zs_U, Ts, tau_s, zs_te)
            acc_s = base[k]
            outs['th_fused']['T1'][k] = d1['fused']
            outs['th_gate']['T1'][k] = d1['fused'] if d1['gain'] > args.delta else acc_s
            # 第 2 轮（双向）：可用分支副本 = 坏时真实标签 + 学生折外伪标签（T_o 前向修正）
            stu_s = train_corrected(Student(model, s).to(DEV), xs, cf1.oof.argmax(1), To_c, args, g, x_lab, y_lab)
            with torch.no_grad():
                zs_val2, zs_U2, zs_te2 = stu_s(norm(s, va[s])), stu_s(xs), stu_s(norm(s, te[s]))
            Ts2, tau_s2 = teacher_stats(zs_val2)
            # 第 2 轮学生（用新老师）；注意 zs_U2 是老师在 U 上的样本内预测，但老师训练用的是学生伪标签而非真实标签
            cf2, _, d2 = student_round(zs_U2, Ts2, tau_s2, zs_te2)
            outs['th_fused_bi']['T1'][k] = d2['fused']
            better_s = acc_pct(zs_val2, va['y']) > acc_pct(zs_val, va['y'])
            acc_s2 = acc_pct(zs_te2, te['y']) if better_s else acc_s
            outs['th_gate_bi']['T1'][k] = d2['fused'] if d2['gain'] > args.delta else acc_s2
            outs['th_gate_bi']['T2'][k] = acc_s2
            # 对照：可用分支副本只用坏时真实标签微调（无跨模态）；以及它当老师的单轮融合
            sup = train_corrected(Student(model, s).to(DEV), None, None, None, args, g, x_lab, y_lab)
            with torch.no_grad():
                zs_val3, zs_U3, zs_te3 = sup(norm(s, va[s])), sup(xs), sup(norm(s, te[s]))
            acc_sup = acc_pct(zs_te3, te['y']) if acc_pct(zs_val3, va['y']) > acc_pct(zs_val, va['y']) else acc_s
            outs['sup_s']['T1'][k] = outs['sup_s']['T2'][k] = acc_sup
            Ts3, tau_s3 = teacher_stats(zs_val3)
            _, _, d3 = student_round(zs_U3, Ts3, tau_s3, zs_te3)
            outs['sup_s_fused']['T1'][k] = d3['fused']
            outs['sup_s_fused']['T2'][k] = acc_sup
            diag[k] = dict(kappa=kappa, mem_pairs=pairs, teacher_U=acc_pct(zs_U, dep['y_true']),
                           teacher2_U=acc_pct(zs_U2, dep['y_true']), r1=d1, r2=d2, sup=d3,
                           test_avail=acc_s, test_avail2=acc_s2, test_sup=acc_sup)
            del cf1, cf2, stu_s, sup
        for kk, v in outs.items():
            res[f'{kk}_r{rho:g}'] = v
        res[f'diag_r{rho:g}'] = diag
    return res


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='0.3,0.5,0.7,0.9,1.0')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--u', type=float, default=0.5)
    pa.add_argument('--rhos', default='0.1,0.3,1.0')
    pa.add_argument('--st_epochs', type=int, default=50)
    pa.add_argument('--st_lr', type=float, default=5e-4)
    pa.add_argument('--aug', type=int, default=1)
    pa.add_argument('--delta', type=float, default=0.01)
    pa.add_argument('--out', default=os.path.join(RESULTS, 'bench_theory.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              rhos=list(map(float, a0.rhos.split(','))), st_epochs=a0.st_epochs, st_lr=a0.st_lr,
                              aug=a0.aug, delta=a0.delta)
    data = load_all()
    res = json.load(open(a0.out)) if os.path.exists(a0.out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                key = f'{sc}/eta{eta:g}/{seed}'
                if key in res:
                    continue
                sched = schedule(sc, seed)
                task = make_task(data, sched, eta, a0.u, seed)
                res[key] = dict(sched=sched, **run_theory(data, task, sched, seed, args))
                torch.cuda.empty_cache()
                json.dump(res, open(a0.out, 'w'))
                print(f'done {key}', flush=True)


if __name__ == '__main__':
    main()
