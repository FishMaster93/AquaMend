"""
统一基准（公平版）：所有方法都给受影响物种加"物种专属专家"，专家只用该物种坏时有标签的数据微调
（+PL 版本再加修好后无标签数据上的自身伪标签）。不受影响物种一律用共享网络。

  single   : 同条件单模态模型 → 专家 = 复制其分支+头，用该物种可用模态的有标签数据微调
  upper    : 从不缺失（L 两路完整）→ 专家 = 复制整个融合网络，用 L 两路完整数据微调
  blank/gen: 普通融合网络（缺失样本送空白 / 生成特征）→ 专家 = 复制整个网络，用其处理后的 L 微调
  MMIN/ShaSpec/MAP: → 专家 = 复制整个网络，用 L（按样本掩码）微调；+PL 再加 U 上的自身伪标签
  ours     : 层 2 专家 = 复制可用分支，用 L 的可用模态有标签数据微调（≡ single 的专家，但骨干是我们的共享网络）
             层 3 = 专家当老师，交叉拟合 + 噪声转移前向修正训练补回模态的学生，贝叶斯融合（p_s·p_o/π）
             ours_bi = 再用 学生折外伪标签（T_o 修正）+ 真实标签 重训可用专家，再训一轮学生
"""
import argparse
import copy
import json
import os

import torch
import torch.nn.functional as F

from framework import DEV, N_PHASE, FusionNet, Norm, load_all
from common import C, blank_like
import bench as B
import theory as TH
from s2_missing import Filler, schedule
from s3_ours import pseudo_label
from s5_baselines import METHODS
from paths import RESULTS  # noqa: E402

OTHER = {'a': 'v', 'v': 'a'}


def acc(z, y):
    return 100 * (z.argmax(1) == y).float().mean().item()


def finetune(model, fwd, xs, y, args, g, extra=None):
    """复制 model，用 CE(fwd(model_copy, idx)) 微调；xs: dict of tensors; extra: (xs2, y2) 伪标签数据。"""
    q = copy.deepcopy(model)
    opt = torch.optim.AdamW(q.parameters(), lr=args.st_lr, weight_decay=1e-4)
    n = len(y)
    n2 = 0 if extra is None else len(extra[1])
    bs = 256
    steps = args.st_epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(args.st_epochs):
        q.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(fwd(q, {k: v[b] for k, v in xs.items()}), y[b])
            if n2:
                r = torch.randint(n2, (len(b),), generator=g).to(DEV)
                loss = loss + F.cross_entropy(fwd(q, {k: v[r] for k, v in extra[0].items()}), extra[1][r])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    q.eval()
    return q


# ------------------------------------------------------------------ 共享网络的训练（复用 bench 的逻辑，返回模型）
def train_single_model(data, task, mod, seed, args):
    import bench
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
        bench.train_phase(model, cur, mem, args, g, old)
        mem = bench.cat_mem(mem, bench.new_mem(cur, args.mem, g))
    model.eval()
    return model, norm, g


def run_all(data, task, sched, seed, args, methods):
    aff = [p for p in range(N_PHASE) if sched[p] != 'av']
    out = {}

    def shared_eval(fn):
        return {ph: fn(ph) for ph in range(N_PHASE)}

    # ---------------- single（每个可用模态一个模型）
    if 'single' in methods:
        r = {}
        for mod in sorted({sched[p] for p in aff}):
            model, norm, g = train_single_model(data, task, mod, seed, args)
            for k in [p for p in aff if sched[p] == mod]:
                t = task[k]
                keep = t['m'][:, 0 if mod == 'a' else 1]
                xs = {mod: norm(mod, t[mod][keep])}
                q = finetune(model, lambda m, x: m.h[mod](m.f[mod](x[mod])), xs, t['y'][keep], args, g)
                te = data[k]['test']
                with torch.no_grad():
                    r[k] = acc(q.h[mod](q.f[mod](norm(mod, te[mod]))), te['y'])
        out['single'] = {'T1': r, 'T2': r}
    # ---------------- upper
    if 'upper' in methods:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        norm = Norm(data)
        model = FusionNet('av').to(DEV)
        mem = None
        for ph in range(N_PHASE):
            t = task[ph]
            cur = dict(a=norm('a', t['a_full']), v=norm('v', t['v_full']), y=t['y'])
            old = copy.deepcopy(model).eval() if mem is not None else None
            B.train_phase(model, cur, mem, args, g, old)
            mem = B.cat_mem(mem, B.new_mem(cur, args.mem, g))
        model.eval()
        r = {}
        with torch.no_grad():
            for ph in range(N_PHASE):
                te = data[ph]['test']
                r[ph] = acc(model(norm('a', te['a']), norm('v', te['v']))['av'], te['y'])
        for k in aff:
            t = task[k]
            q = finetune(model, lambda m, x: m(x['a'], x['v'])['av'],
                         dict(a=norm('a', t['a_full']), v=norm('v', t['v_full'])), t['y'], args, g)
            te = data[k]['test']
            with torch.no_grad():
                r[k] = acc(q(norm('a', te['a']), norm('v', te['v']))['av'], te['y'])
        out['upper'] = {'T1': r, 'T2': r}
    # ---------------- blank / gen
    for mth in ['blank', 'gen']:
        if mth not in methods:
            continue
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        norm = Norm(data)
        model = FusionNet('av').to(DEV)
        fl = Filler(mth)
        mem, filled = None, {}
        for ph in range(N_PHASE):
            t = task[ph]
            a, v, m = t['a'].clone(), t['v'].clone(), t['m']
            if m.all(1).any():
                fl.see_complete(a[m.all(1)], v[m.all(1)])
            if mth == 'gen' and fl.n > 0:
                if (~m[:, 1]).any():
                    v[~m[:, 1]] = fl.fill('v', a[~m[:, 1]])
                if (~m[:, 0]).any():
                    a[~m[:, 0]] = fl.fill('a', v[~m[:, 0]])
            cur = dict(a=norm('a', a), v=norm('v', v), y=t['y'])
            filled[ph] = cur
            old = copy.deepcopy(model).eval() if mem is not None else None
            B.train_phase(model, cur, mem, args, g, old)
            mem = B.cat_mem(mem, B.new_mem(cur, args.mem, g))
        model.eval()
        res = {'T1': {}, 'T2': {}}
        experts = {k: finetune(model, lambda m, x: m(x['a'], x['v'])['av'], dict(a=filled[k]['a'], v=filled[k]['v']),
                               filled[k]['y'], args, g) for k in aff}
        with torch.no_grad():
            for proto in ['T1', 'T2']:
                for ph in range(N_PHASE):
                    a, v, m, y = B.test_inputs(data, ph, sched, proto)
                    if mth == 'gen' and proto == 'T2' and sched[ph] != 'av':
                        if sched[ph] == 'a':
                            v = fl.fill('v', a)
                        else:
                            a = fl.fill('a', v)
                    mdl = experts.get(ph, model)
                    res[proto][ph] = acc(mdl(norm('a', a), norm('v', v))['av'], y)
        out[mth] = res
    # ---------------- 已发表方法（+PL）
    for mth in ['MMIN', 'ShaSpec', 'MAP']:
        if mth not in methods:
            continue
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        norm = Norm(data)
        model = METHODS[mth]().to(DEV)
        mem = None
        for ph in range(N_PHASE):
            t = task[ph]
            cur = dict(a=norm('a', t['a']), v=norm('v', t['v']), y=t['y'], m=t['m'])
            old = copy.deepcopy(model).eval() if mem is not None else None
            B.train_bl(model, old, cur, mem, args.epochs, args.lr, g, kd=args.kd)
            mem = B.cat_mem(mem, B.new_mem(cur, args.mem, g))
        model.eval()
        fwd = lambda m, x: m(x['a'], x['v'], x['m'])  # noqa: E731
        for variant in ['base', 'PL']:
            experts = {}
            for k in aff:
                t = task[k]
                xs = dict(a=norm('a', t['a']), v=norm('v', t['v']), m=t['m'])
                extra = None
                if variant == 'PL':
                    dep = B.pool(task, k, 1.0, seed, norm)
                    mm = torch.ones(len(dep['a']), 2, dtype=torch.bool, device=DEV)
                    mm[:, B.COL[sched[k]]] = False
                    with torch.no_grad():
                        p = model(dep['a'], dep['v'], mm).softmax(1)
                    sel, yh = pseudo_label(p, 0.8)
                    extra = (dict(a=dep['a'][sel], v=dep['v'][sel],
                                  m=torch.ones(len(sel), 2, dtype=torch.bool, device=DEV)), yh)
                experts[k] = finetune(model, fwd, xs, t['y'], args, g, extra)
            res = {'T1': {}, 'T2': {}}
            with torch.no_grad():
                for proto in ['T1', 'T2']:
                    for ph in range(N_PHASE):
                        a, v, m, y = B.test_inputs(data, ph, sched, proto)
                        res[proto][ph] = acc(experts.get(ph, model)(norm('a', a), norm('v', v), m), y)
            out[mth if variant == 'base' else mth + '+PL'] = res
    # ---------------- ours
    if 'ours' in methods:
        model, mem, norm, g = TH.build_shared(data, task, seed, args)
        base = {}
        with torch.no_grad():
            for ph in range(N_PHASE):
                te = data[ph]['test']
                o_ = model(norm('a', te['a']), norm('v', te['v']))
                base[ph] = acc(o_['av' if sched[ph] == 'av' else sched[ph]], te['y'])
        out['MA'] = {'T1': dict(base), 'T2': dict(base)}
        exp_s, diag = {}, {}
        res_exp = {'T1': dict(base), 'T2': dict(base)}
        for k in aff:
            s = sched[k]
            t = task[k]
            keep = t['m'][:, 0 if s == 'a' else 1]
            exp_s[k] = TH.train_corrected(TH.Student(model, s).to(DEV), None, None, None, args, g,
                                          norm(s, t[s][keep]), t['y'][keep])
            te = data[k]['test']
            with torch.no_grad():
                res_exp['T1'][k] = res_exp['T2'][k] = acc(exp_s[k](norm(s, te[s])), te['y'])
        out['ours_expert'] = res_exp
        for rho in args.rhos:
            r1 = {'T1': dict(res_exp['T1']), 'T2': dict(res_exp['T2'])}
            r2 = {'T1': dict(res_exp['T1']), 'T2': dict(res_exp['T2'])}
            for k in aff:
                s, o = sched[k], OTHER[sched[k]]
                t = task[k]
                dep = B.pool(task, k, rho, seed, norm)
                va, te = data[k]['val'], data[k]['test']
                pi = torch.bincount(t['y'], minlength=C).float()
                pi = pi / pi.sum()
                keep = t['m'][:, 0 if s == 'a' else 1]
                x_lab, y_lab = norm(s, t[s][keep]), t['y'][keep]

                def one_round(teacher):
                    with torch.no_grad():
                        zs_val, zs_U, zs_te = teacher(norm(s, va[s])), teacher(dep[s]), teacher(norm(s, te[s]))
                    Ts = TH.conf_matrix(va['y'], zs_val.argmax(1))
                    if args.plain:   # 最终方法：普通伪标签（不做噪声修正）
                        Ts = torch.eye(C, device=DEV)
                    tau_s = TH.fit_temperature_nll(zs_val, va['y'])
                    # 坏时也有部分两路完整的有标签样本（η<1）：学生同时用它们的真实标签（干净 CE）
                    full = t['m'].all(1)
                    xo_lab = norm(o, t[o][full]) if (args.use_lab and full.any()) else None
                    yo_lab = t['y'][full] if xo_lab is not None else None
                    cf = TH.CrossFit(model, o, dep[o], zs_U.argmax(1), Ts, args, g, x_lab=xo_lab, y_lab=yo_lab)
                    tau_o = TH.fit_temperature_nll(cf.oof, zs_U.argmax(1)) if args.tau_o == 'pl' else 1.0
                    zo_te = cf.predict(norm(o, te[o]))
                    q = (zs_te / tau_s).softmax(1) * (zo_te / tau_o).softmax(1) / pi[None]
                    To_hat = TH.moment_T(Ts, pi, TH.joint(zs_U.argmax(1), cf.oof.argmax(1)))
                    return cf, To_hat, acc(q, te['y']), dict(student_oof=acc(cf.oof, dep['y_true']),
                                                            teacher_U=acc(zs_U, dep['y_true']), tau_s=tau_s, tau_o=tau_o)
                cf, To_hat, a1, d1 = one_round(exp_s[k])
                r1['T1'][k] = a1
                # 双向：可用专家用 真实标签 + 学生折外伪标签（T_o 前向修正）重训，再训一轮学生
                exp2 = TH.train_corrected(TH.Student(model, s).to(DEV), dep[s], cf.oof.argmax(1), To_hat, args, g,
                                          x_lab, y_lab)
                with torch.no_grad():
                    better = acc(exp2(norm(s, va[s])), va['y']) >= acc(exp_s[k](norm(s, va[s])), va['y'])
                teacher2 = exp2 if better else exp_s[k]
                _, _, a2, d2 = one_round(teacher2)
                r2['T1'][k] = a2
                with torch.no_grad():
                    r2['T2'][k] = acc(teacher2(norm(s, te[s])), te['y'])
                diag[k] = dict(r1=d1, r2=d2, bi_used=bool(better))
                del cf, exp2
            out[f'ours_r{rho:g}'] = r1
            out[f'ours_bi_r{rho:g}'] = r2
            out[f'diag_r{rho:g}'] = diag
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='0.3,0.5,0.7,0.9,1.0')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--u', type=float, default=0.5)
    pa.add_argument('--rhos', default='0.1,0.3,1.0')
    pa.add_argument('--methods', default='single,upper,blank,gen,MMIN,ShaSpec,MAP,ours')
    pa.add_argument('--st_epochs', type=int, default=50)
    pa.add_argument('--st_lr', type=float, default=5e-4)
    pa.add_argument('--aug', type=int, default=1)
    pa.add_argument('--tau_o', default='1')
    pa.add_argument('--use_lab', type=int, default=0, help='学生是否也用坏时两路完整的有标签样本')
    pa.add_argument('--lab_w', default='one', help='one / prop：干净标签项的权重')
    pa.add_argument('--split', default='random', help='random / time：受影响物种坏时与修好后数据的划分方式')
    pa.add_argument('--plain', type=int, default=0, help='1 = 普通伪标签（最终方法）')
    pa.add_argument('--out', default=os.path.join(RESULTS, 'bench2.json'))
    a0 = pa.parse_args()
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              rhos=list(map(float, a0.rhos.split(','))), st_epochs=a0.st_epochs, st_lr=a0.st_lr,
                              aug=a0.aug, tau_o=a0.tau_o, use_lab=a0.use_lab, lab_w=a0.lab_w, plain=a0.plain)
    data = load_all()
    B.SPLIT_MODE = a0.split
    methods = a0.methods.split(',')
    res = json.load(open(a0.out)) if os.path.exists(a0.out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                key = f'{sc}/eta{eta:g}/{seed}'
                if key in res:
                    continue
                sched = schedule(sc, seed)
                task = B.make_task(data, sched, eta, a0.u, seed)
                res[key] = dict(sched=sched, **run_all(data, task, sched, seed, args, methods))
                torch.cuda.empty_cache()
                json.dump(res, open(a0.out, 'w'))
                print(f'done {key}', flush=True)


if __name__ == '__main__':
    main()
