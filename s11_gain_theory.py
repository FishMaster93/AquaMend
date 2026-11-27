"""
点 3：跨模态补学增益的理论（最优线索整合 / 费舍尔信息相加）验证。

模型：C 类对称高斯证据，可区分度 d 与准确率 A = g(d) = ∫ φ(x−d) Φ(x)^{C−1} dx 一一对应。
条件独立 ⇒ d_f = sqrt(d_s² + d_o²)  ⇒  预测融合准确率 Â_f = g(sqrt(g⁻¹(A_s)² + g⁻¹(A_o)²))。

验证 1（现在）：用完整训练的单模态 / 融合模型（A_step1_v2.json，3 seed，逐物种测试准确率），
  比较预测的 Â_f 与真实的音视频融合准确率；检验 r = d_v / d_a 在物种间是否稳定（留一物种预测 A_v）。
验证 2（--bench）：用 bench2.json，对每个受影响物种实例，用 A_s（专家在可用模态验证集… 这里用测试近似：
  单模态专家准确率）与 留一物种的 r 预测增益，比较真实增益（ours_r1 − single）。
"""
import os
import argparse
import json

import numpy as np
from scipy import integrate, optimize, stats
from paths import RESULTS  # noqa: E402

C = 4


def g(d, C=C):
    f = lambda x: stats.norm.pdf(x - d) * stats.norm.cdf(x) ** (C - 1)  # noqa: E731
    return integrate.quad(f, -10, 10 + d)[0]


def ginv(A, C=C):
    A = float(np.clip(A, 1 / C + 1e-4, 1 - 1e-6))
    return optimize.brentq(lambda d: g(d, C) - A, 0, 12)


RHO = 0.0   # 两路证据噪声相关系数；check2 中用完整物种拟合


def dfuse(ds, do, rho):
    return np.sqrt(max((ds ** 2 + do ** 2 - 2 * rho * ds * do) / (1 - rho ** 2), max(ds, do) ** 2))


def fuse_pred(As, Ao, rho=None):
    return g(dfuse(ginv(As), ginv(Ao), RHO if rho is None else rho))


def fit_rho(rows):
    """rows: (A_a, A_v, A_av) 完整物种；拟合使预测融合与真实融合的均方误差最小的 ρ。"""
    return optimize.minimize_scalar(lambda r: np.mean([(fuse_pred(a, v, r) - av) ** 2 for a, v, av in rows]),
                                    bounds=(0, 0.9), method='bounded').x


def check1():
    s1 = json.load(open(os.path.join(RESULTS, 'A_step1_v2.json')))
    rows = []
    for i in range(3):
        for p in range(7):
            Aa = s1['er/a'][i]['final']['per'][str(p)] / 100
            Av = s1['er/v'][i]['final']['per'][str(p)] / 100
            Aav = s1['er/av'][i]['final']['per'][str(p)] / 100
            rows.append((p, Aa, Av, Aav, fuse_pred(Aa, Av), ginv(Aa), ginv(Av)))
    R = np.array(rows)
    print('验证 1a：可区分度平方相加能否预测真实融合准确率（3 seed 平均，逐物种）')
    print('  物种  声音   画面   真实融合  预测融合   误差    d_a    d_v   d_v/d_a')
    for p in range(7):
        m = R[R[:, 0] == p].mean(0)
        print(f'  {p:4d} {100 * m[1]:5.1f} {100 * m[2]:6.1f} {100 * m[3]:8.1f} {100 * m[4]:8.1f} {100 * (m[4] - m[3]):+6.1f}'
              f'  {m[5]:5.2f}  {m[6]:5.2f}  {m[6] / m[5]:5.2f}')
    err = 100 * (R[:, 4] - R[:, 3])
    print(f'  预测误差：平均 {err.mean():+.2f}，平均绝对 {np.abs(err).mean():.2f}；相关系数 r = {np.corrcoef(R[:, 4], R[:, 3])[0, 1]:.3f}')
    base = 100 * (np.maximum(R[:, 1], R[:, 2]) - R[:, 3])
    print(f'  对照（预测 = 较强单模态）：平均绝对误差 {np.abs(base).mean():.2f}')
    # 1b：r = d_v/d_a 的稳定性；留一物种预测 A_v（只知道 A_a）
    print('\n验证 1b：留一物种，用其他物种的 d_v/d_a 中位数 + 本物种 A_a 预测 A_v 和融合准确率')
    e_v, e_f = [], []
    for p in range(7):
        others = R[R[:, 0] != p]
        ratio = np.median(others[:, 6] / others[:, 5])
        for row in R[R[:, 0] == p]:
            Av_hat = g(ratio * row[5])
            e_v.append(100 * (Av_hat - row[2]))
            e_f.append(100 * (fuse_pred(row[1], Av_hat) - row[3]))
        print(f'  物种 {p}: 比例 {ratio:.2f} | 预测画面 {100 * np.mean([g(ratio * r_[5]) for r_ in R[R[:, 0] == p]]):5.1f} '
              f'真实 {100 * R[R[:, 0] == p][:, 2].mean():5.1f} | 预测融合 '
              f'{100 * np.mean([fuse_pred(r_[1], g(ratio * r_[5])) for r_ in R[R[:, 0] == p]]):5.1f} '
              f'真实 {100 * R[R[:, 0] == p][:, 3].mean():5.1f}')
    print(f'  平均绝对误差：画面 {np.mean(np.abs(e_v)):.2f}，融合 {np.mean(np.abs(e_f)):.2f}')
    ratios = R[:, 6] / R[:, 5]
    print(f'  d_v/d_a：均值 {ratios.mean():.2f}，标准差 {ratios.std():.2f}，范围 {ratios.min():.2f}–{ratios.max():.2f}')
    return R


def check2(path):
    """bench2：真实增益 = ours_r1 − single（受影响物种实例）；预测增益用 单模态专家准确率 A_s
    与 共享单模态参照中完整物种的 d_o/d_s 比例（这里用 A_step1_v2 的全局比例近似）。"""
    s1 = json.load(open(os.path.join(RESULTS, 'A_step1_v2.json')))
    res = json.load(open(path))
    pts = []
    for key, r in res.items():
        sched = r['sched']
        for p in range(7):
            if sched[p] == 'av' or 'ours_r1' not in r:
                continue
            s = sched[p]
            o = 'v' if s == 'a' else 'a'
            As = r['single']['T1'][str(p)] / 100
            # 留一物种的模态强弱比例（来自完整训练参照，不用本物种）
            rat, full = [], []
            for i in range(3):
                for q in range(7):
                    if q == p:
                        continue
                    da = ginv(s1[f'er/{s}'][i]['final']['per'][str(q)] / 100)
                    do = ginv(s1[f'er/{o}'][i]['final']['per'][str(q)] / 100)
                    rat.append(do / da)
                    full.append(tuple(s1[f'er/{m}'][i]['final']['per'][str(q)] / 100 for m in ['a', 'v', 'av']))
            rho = fit_rho(full)
            Ao_hat = g(np.median(rat) * ginv(As))
            pred = fuse_pred(As, Ao_hat, rho) - As
            real = (r['ours_r1']['T1'][str(p)] - r['single']['T1'][str(p)]) / 100
            pts.append((key, p, s, As, pred, real))
    P = np.array([(x[3], x[4], x[5]) for x in pts])
    print(f'\n验证 2：预测增益 vs 真实增益（{len(pts)} 个受影响物种实例）')
    print(f'  相关系数 r = {np.corrcoef(P[:, 1], P[:, 2])[0, 1]:.3f}；Spearman = {stats.spearmanr(P[:, 1], P[:, 2]).correlation:.3f}')
    for s in ['a', 'v']:
        sel = np.array([x[2] == s for x in pts])
        if sel.any():
            print(f'  只剩{"声音" if s == "a" else "画面"}: 预测 {100 * P[sel, 1].mean():+.2f}  真实 {100 * P[sel, 2].mean():+.2f}  （{sel.sum()} 个）')
    for thr in [0.01, 0.02]:
        dec = P[:, 1] > thr
        print(f'  决策规则 预测增益>{100 * thr:.0f} 点 才补学：启用 {dec.sum()}/{len(dec)}，'
              f'启用者真实增益 {100 * P[dec, 2].mean():+.2f}，未启用者真实增益 {100 * P[~dec, 2].mean() if (~dec).any() else float("nan"):+.2f}')


if __name__ == '__main__':
    pa = argparse.ArgumentParser()
    pa.add_argument('--bench', default='')
    a = pa.parse_args()
    check1()
    if a.bench:
        check2(a.bench)


def label_info_eff(A, C=C):
    """对称噪声信道下，伪标签传递的标签信息比例 e = I(Y;Ŷ)/H(Y)（Y 均匀）。"""
    A = float(np.clip(A, 1 / C + 1e-6, 1 - 1e-9))
    H_cond = -(A * np.log(A) + (1 - A) * np.log((1 - A) / (C - 1)))
    return (np.log(C) - H_cond) / np.log(C)


def check3(path, show=True, ours_path=None):
    """带"伪标签学习效率"折扣的预测：d_o_eff = sqrt(e(A_s)) · d_o_hat，再做有相关的线索整合。"""
    s1 = json.load(open(os.path.join(RESULTS, 'A_step1_v2.json')))
    res = json.load(open(path))
    if ours_path:   # 单模态来自 path，我们的方法来自 ours_path
        ours = json.load(open(ours_path))
        res = {k: dict(v, ours_r1=ours[k]['ours_r1']) for k, v in res.items() if k in ours and 'ours_r1' in ours[k]}
    pts = []
    cache = {}
    for key, r in res.items():
        sched = r['sched']
        for p in range(7):
            if sched[p] == 'av' or 'ours_r1' not in r or 'single' not in r:
                continue
            s = sched[p]
            o = 'v' if s == 'a' else 'a'
            if (p, s) not in cache:
                rat, full = [], []
                for i in range(3):
                    for q in range(7):
                        if q == p:
                            continue
                        da = ginv(s1[f'er/{s}'][i]['final']['per'][str(q)] / 100)
                        do = ginv(s1[f'er/{o}'][i]['final']['per'][str(q)] / 100)
                        rat.append(do / da)
                        full.append(tuple(s1[f'er/{m}'][i]['final']['per'][str(q)] / 100 for m in ['a', 'v', 'av']))
                cache[(p, s)] = (np.median(rat), fit_rho(full))
            ratio, rho = cache[(p, s)]
            As = r['single']['T1'][str(p)] / 100
            ds = ginv(As)
            do = ratio * ds
            up = g(dfuse(ds, do, rho)) - As
            e = label_info_eff(As)
            exp_ = g(dfuse(ds, np.sqrt(e) * do, rho)) - As
            real = (r['ours_r1']['T1'][str(p)] - r['single']['T1'][str(p)]) / 100
            pts.append((key, p, s, As, up, exp_, real, e))
    P = np.array([x[3:] for x in pts], dtype=float)
    if show:
        print(f'\n验证 3：带效率折扣的增益预测（{len(pts)} 个受影响物种实例）')
        print(f'  上界预测  vs 真实：r = {np.corrcoef(P[:, 1], P[:, 3])[0, 1]:.3f}，平均绝对误差 {100 * np.abs(P[:, 1] - P[:, 3]).mean():.2f}')
        print(f'  期望预测  vs 真实：r = {np.corrcoef(P[:, 2], P[:, 3])[0, 1]:.3f}，平均绝对误差 {100 * np.abs(P[:, 2] - P[:, 3]).mean():.2f}')
        for s in ['a', 'v']:
            sel = np.array([x[2] == s for x in pts])
            if sel.any():
                print(f'  只剩{"声音" if s == "a" else "画面"}（{sel.sum()} 个）：老师 {100 * P[sel, 0].mean():.1f}，效率 e={P[sel, 4].mean():.2f}，'
                      f'上界 {100 * P[sel, 1].mean():+.2f}，期望 {100 * P[sel, 2].mean():+.2f}，真实 {100 * P[sel, 3].mean():+.2f}')
        for thr in [0.01, 0.02, 0.03]:
            dec = P[:, 2] > thr
            print(f'  决策：期望增益>{100 * thr:.0f} 点才补学 → 启用 {dec.sum()}/{len(dec)}，启用者真实 '
                  f'{100 * P[dec, 3].mean() if dec.any() else float("nan"):+.2f}，未启用者真实 '
                  f'{100 * P[~dec, 3].mean() if (~dec).any() else float("nan"):+.2f}')
    return pts


def check4(path, ours_path=None, form='strength'):
    """相关性继承：ρ_eff = ρ + (1−ρ)·λ；form='strength'：λ = k·(A_s−1/C)/(1−1/C)；form='const'：λ = k。
    留一物种拟合 k（按物种编号分组），预测增益并与真实增益比较。"""
    pts = check3(path, show=False, ours_path=ours_path)
    s1 = json.load(open(os.path.join(RESULTS, 'A_step1_v2.json')))
    rows = []
    for (key, p, s, As, up, exp_, real, e) in pts:
        o = 'v' if s == 'a' else 'a'
        rat, full = [], []
        for i in range(3):
            for q in range(7):
                if q == p:
                    continue
                rat.append(ginv(s1[f'er/{o}'][i]['final']['per'][str(q)] / 100) / ginv(s1[f'er/{s}'][i]['final']['per'][str(q)] / 100))
                full.append(tuple(s1[f'er/{m}'][i]['final']['per'][str(q)] / 100 for m in ['a', 'v', 'av']))
        rows.append(dict(p=p, s=s, As=As, ds=ginv(As), ratio=np.median(rat), rho=fit_rho(full), real=real, up=up))
    ks = np.linspace(0, 1, 41)

    def pred(r, k):
        a_norm = (r['As'] - 1 / C) / (1 - 1 / C)
        lam = k * (a_norm if form == 'strength' else 1.0)
        rho_eff = min(0.99, r['rho'] + (1 - r['rho']) * lam)
        return g(dfuse(r['ds'], r['ratio'] * r['ds'], rho_eff)) - r['As']
    table = {(i, j): pred(r, k) for i, r in enumerate(rows) for j, k in enumerate(ks)}
    preds = np.zeros(len(rows))
    species = sorted({r['p'] for r in rows})
    kfit = {}
    for sp in species:
        tr = [i for i, r in enumerate(rows) if r['p'] != sp]
        j = int(np.argmin([np.mean([(table[(i, jj)] - rows[i]['real']) ** 2 for i in tr]) for jj in range(len(ks))]))
        kfit[sp] = ks[j]
        for i, r in enumerate(rows):
            if r['p'] == sp:
                preds[i] = table[(i, j)]
    real = np.array([r['real'] for r in rows])
    print(f'\n验证 4：相关性继承（λ {"∝ 老师强度" if form == "strength" else "= 常数"}，留一物种拟合 k）  {len(rows)} 个实例')
    print(f'  每折拟合的 k：{ {int(sp): round(float(k), 3) for sp, k in kfit.items()} }')
    print(f'  预测 vs 真实：r = {np.corrcoef(preds, real)[0, 1]:.3f}，Spearman = {stats.spearmanr(preds, real).correlation:.3f}，'
          f'平均绝对误差 {100 * np.abs(preds - real).mean():.2f}（上界预测 {100 * np.abs(np.array([r["up"] for r in rows]) - real).mean():.2f}）')
    for s in ['a', 'v']:
        sel = np.array([r['s'] == s for r in rows])
        if sel.any():
            print(f'  只剩{"声音" if s == "a" else "画面"}（{sel.sum()} 个）：预测 {100 * preds[sel].mean():+.2f}，真实 {100 * real[sel].mean():+.2f}')
    for thr in [0.01, 0.02, 0.03]:
        dec = preds > thr
        print(f'  决策：预测增益>{100 * thr:.0f} 点才补学 → 启用 {dec.sum()}/{len(dec)}，启用者真实 '
              f'{100 * real[dec].mean() if dec.any() else float("nan"):+.2f}，未启用者真实 '
              f'{100 * real[~dec].mean() if (~dec).any() else float("nan"):+.2f}')
    return rows, preds
