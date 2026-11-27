"""
文章 A 第 3 步：我们的方法（常规融合框架 + 经验回放，不用 HAIL）。

组件 1 模态感知持续学习（MA）：
  每条样本带可用标记 m=(有音频, 有视频)。损失按样本屏蔽：
    CE(h_a) 只算有音频的样本，CE(h_v) 只算有视频的样本，CE(h_av) 只算两者都有的样本。
  缺失的那一路不补任何东西，不产生梯度；回放池里也带着可用标记。
  可选 drop：完整物种训练时加模态 dropout（对单模态头而言就是多一份监督，这里用掩码实现：
    随机把一部分完整样本的某一路标成不可用）。
  推理：
    一直缺（T2）：用可用模态的头
    恢复后（T1）未自训练：mask = 仍用学习时可用模态的头；av = 直接用融合头
组件 2 恢复后跨模态无标签自训练（ST）：
  设备修好后，缺模态物种产生无标签完整数据（取该物种 train split 的 frac 比例，隐藏标签）。
  老师 = 学习时可用模态的头（单模态，可靠），对无标签数据打伪标签；类均衡地按 margin 保留 keep 比例。
  用 伪标签完整样本（训练 h_av、h_v/h_a 中原本缺失的那一路）+ 回放池 一起微调，可迭代 rounds 轮
  （第 2 轮起老师 = 融合头与可用头概率平均）。
  推理：融合头 av，或 ens = 融合头与可用头概率平均。
  oracle：用真实标签微调（自训练的上限）。
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from framework import C, DEV, N_PHASE, FusionNet, Norm, load_all
from s2_missing import schedule, wavg
from paths import RESULTS  # noqa: E402

MODS = {'av': (True, True), 'a': (True, False), 'v': (False, True)}


def masked_loss(out, y, m):
    ma, mv = m[:, 0].float(), m[:, 1].float()
    mav = ma * mv
    loss = 0
    for head, w in (('a', ma), ('v', mv), ('av', mav)):
        if w.sum() > 0:
            loss = loss + (F.cross_entropy(out[head], y, reduction='none') * w).sum() / w.sum().clamp_min(1)
    return loss


def train(model, cur, mem, epochs, lr, args, g, drop=0.0):
    """cur / mem: dict(a, v, y, m)。"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    n, bs = len(cur['y']), args.bs
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            a, v, y, m = cur['a'][b], cur['v'][b], cur['y'][b], cur['m'][b].clone()
            if mem is not None:
                r = torch.randint(len(mem['y']), (len(b),), generator=g).to(DEV)
                a, v, y = torch.cat([a, mem['a'][r]]), torch.cat([v, mem['v'][r]]), torch.cat([y, mem['y'][r]])
                m = torch.cat([m, mem['m'][r]])
            if drop > 0:  # 模态 dropout：完整样本以 drop 概率屏蔽一路（只影响融合头的监督）
                full = m.all(1)
                u = torch.rand(len(y), generator=g).to(DEV)
                kill = full & (u < drop)
                side = torch.rand(len(y), generator=g).to(DEV) < 0.5
                m[kill & side, 0] = False
                m[kill & ~side, 1] = False
            loss = masked_loss(model(a, v), y, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()


def balanced_idx(y, n, g):
    per = n // C
    out = []
    for c in range(C):
        ic = (y == c).nonzero().squeeze(1)
        out.append(ic[torch.randperm(len(ic), generator=g).to(DEV)][:per])
    return torch.cat(out)


@torch.no_grad()
def probs(model, a, v):
    model.eval()
    return {k: o.softmax(1) for k, o in model(a, v).items()}


def pseudo_label(p, keep):
    """类均衡地按 margin 保留每个伪类中 keep 比例的样本。"""
    top2 = p.topk(2, 1).values
    margin = top2[:, 0] - top2[:, 1]
    yh = p.argmax(1)
    sel = []
    for c in range(C):
        ic = (yh == c).nonzero().squeeze(1)
        k = max(1, int(keep * len(ic))) if len(ic) else 0
        sel.append(ic[margin[ic].argsort(descending=True)[:k]])
    sel = torch.cat(sel)
    return sel, yh[sel]


def evaluate(model, data, norm, sched, mode):
    """mode: 'mask'（缺模态物种用学习时可用的头）/ 'av' / 'ens'；T2 一律用可用头。"""
    model.eval()
    out = {'T1': {}, 'T2': {}}
    with torch.no_grad():
        for ph in range(N_PHASE):
            te = data[ph]['test']
            p = probs(model, norm('a', te['a']), norm('v', te['v']))
            s = sched[ph]
            if s == 'av':
                pt1 = pt2 = p['av']
            else:
                pt2 = p[s]
                pt1 = {'mask': p[s], 'av': p['av'], 'ens': (p['av'] + p[s]) / 2}[mode]
            for k, pp in (('T1', pt1), ('T2', pt2)):
                out[k][ph] = 100 * (pp.argmax(1) == te['y']).float().mean().item()
    return out


def summarize(data, o, sched, single_per):
    miss = [p for p in range(N_PHASE) if sched[p] != 'av']
    comp = [p for p in range(N_PHASE) if sched[p] == 'av']
    return dict(T1_miss=wavg(data, o['T1'], miss), T2_miss=wavg(data, o['T2'], miss),
                T1_comp=wavg(data, o['T1'], comp), T1_all=wavg(data, o['T1'], range(N_PHASE)),
                single_miss=wavg(data, single_per, miss), per=o)


def run(data, sched, seed, args, single_per):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    norm = Norm(data)
    model = FusionNet('av').to(DEV)
    mem = None
    for ph in range(N_PHASE):
        d = data[ph]['train']
        ma, mv = MODS[sched[ph]]
        a = norm('a', d['a']) if ma else torch.zeros_like(d['a'])
        v = norm('v', d['v']) if mv else torch.zeros_like(d['v'])
        m = torch.tensor([[ma, mv]], device=DEV).expand(len(d['y']), 2).clone()
        cur = dict(a=a, v=v, y=d['y'], m=m)
        train(model, cur, mem, args.epochs, args.lr, args, g, drop=args.drop)
        idx = balanced_idx(d['y'], args.mem, g)
        new = {k: cur[k][idx] for k in cur}
        mem = new if mem is None else {k: torch.cat([mem[k], new[k]]) for k in mem}

    res = {}
    for mode in ['mask', 'av']:
        res[f'MA/{mode}'] = summarize(data, evaluate(model, data, norm, sched, mode), sched, single_per)
    miss = [p for p in range(N_PHASE) if sched[p] != 'av']
    if not miss:
        return res
    for frac in args.fracs:
        # 部署期无标签完整数据
        dep = {}
        for k in miss:
            tr = data[k]['train']
            gg = torch.Generator().manual_seed(seed * 100 + k)
            idx = torch.randperm(len(tr['y']), generator=gg)[:max(50, int(frac * len(tr['y'])))].to(DEV)
            dep[k] = dict(a=norm('a', tr['a'][idx]), v=norm('v', tr['v'][idx]), y_true=tr['y'][idx])
        for variant in args.variants:
            q = copy.deepcopy(model)
            for rnd in range(args.rounds):
                A, V, Y = [], [], []
                for k in miss:
                    s = sched[k]
                    p = probs(q, dep[k]['a'], dep[k]['v'])
                    if variant == 'oracle':
                        sel, yh = torch.arange(len(dep[k]['y_true']), device=DEV), dep[k]['y_true']
                    else:
                        teacher = p[s] if rnd == 0 else (p[s] + p['av']) / 2
                        sel, yh = pseudo_label(teacher, args.keep)
                    A.append(dep[k]['a'][sel]); V.append(dep[k]['v'][sel]); Y.append(yh)
                Y = torch.cat(Y)
                # 伪标签完整样本：三个头都训练（融合头、原本缺失那一路的头、可用那一路的头）
                m = torch.ones(len(Y), 2, dtype=torch.bool, device=DEV)
                cur = dict(a=torch.cat(A), v=torch.cat(V), y=Y, m=m)
                train(q, cur, mem, args.st_epochs, args.st_lr, args, g)
            for mode in ['av', 'ens']:
                res[f'ST-{variant}/f{frac:g}/{mode}'] = summarize(data, evaluate(q, data, norm, sched, mode), sched, single_per)
            del q
            torch.cuda.empty_cache()
    return res


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--schedules', default='paper,rand_p0.3,rand_p0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--epochs', type=int, default=15)
    pa.add_argument('--bs', type=int, default=256)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--wd', type=float, default=1e-4)
    pa.add_argument('--mem', type=int, default=400)
    pa.add_argument('--drop', type=float, default=0.0)
    pa.add_argument('--fracs', default='0.1,0.3,1.0')
    pa.add_argument('--variants', default='pl,oracle')
    pa.add_argument('--keep', type=float, default=0.6)
    pa.add_argument('--rounds', type=int, default=1)
    pa.add_argument('--st_epochs', type=int, default=10)
    pa.add_argument('--st_lr', type=float, default=5e-4)
    pa.add_argument('--out', default=os.path.join(RESULTS, 'A_step3.json'))
    args = pa.parse_args()
    args.fracs = list(map(float, args.fracs.split(',')))
    args.variants = args.variants.split(',')
    data = load_all()
    single = json.load(open(os.path.join(RESULTS, 'A_step1.json')))
    seeds = list(map(int, args.seeds.split(',')))
    res = {}
    for sc in args.schedules.split(','):
        runs = []
        for i, seed in enumerate(seeds):
            sched = schedule(sc, seed)
            sper = {p: single[f'er/{sched[p]}'][i]['final']['per'][str(p)] for p in range(N_PHASE) if sched[p] != 'av'}
            runs.append(run(data, sched, seed, args, sper))
        res[sc] = runs
        print(f'\n===== schedule {sc}  (单模态参照 {np.mean([r["MA/mask"]["single_miss"] for r in runs]):.2f})', flush=True)
        for key in runs[0]:
            m = {k: np.mean([r[key][k] for r in runs]) for k in ['T1_miss', 'T2_miss', 'T1_comp', 'T1_all']}
            print(f'  {key:24s} 缺模态物种: 恢复后 {m["T1_miss"]:6.2f}  一直缺 {m["T2_miss"]:6.2f} '
                  f'| 完整物种 {m["T1_comp"]:6.2f} | 全部 {m["T1_all"]:6.2f}', flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
