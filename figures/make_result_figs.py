"""结果图（沿用 HAIL 结果图风格：tab10 颜色、各方法不同标记与线型、我们=粗青色点划线+十字、上界=黑色虚线、浅色虚线网格）。"""
import json
import sys
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import FEATURES, RESULTS, FIGS  # noqa: E402

OUT = FIGS
os.makedirs(OUT, exist_ok=True)
R = RESULTS
plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.linestyle': (0, (4, 3)), 'grid.color': '#d0d0d0',
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'savefig.dpi': 300, 'pdf.fonttype': 42})
data = torch.load(FEATURES, weights_only=False)
NT = {p: len(data[p]['test']['y']) for p in range(7)}
OURS = dict(color='#17becf', lw=3.2, ls='-.', marker='P', ms=11, mec='#17becf', zorder=10)
STYLE = {
    'single': ('Unimodal', dict(color='#7f7f7f', ls=':', marker='o', ms=6)),
    'blank': ('Blank imputation', dict(color='#1f77b4', ls='-', marker='s', ms=6)),
    'gen': ('Generative imputation', dict(color='#ff7f0e', ls='--', marker='^', ms=6)),
    'MMIN': ('MMIN', dict(color='#2ca02c', ls='-.', marker='D', ms=5.5)),
    'ShaSpec': ('ShaSpec', dict(color='#d62728', ls=':', marker='v', ms=6)),
    'MAP': ('MAP', dict(color='#9467bd', ls='--', marker='p', ms=6.5)),
    'MMIN+PL': ('MMIN + PL', dict(color='#8c564b', ls='-.', marker='<', ms=6)),
    'ShaSpec+PL': ('ShaSpec + PL', dict(color='#e377c2', ls=':', marker='X', ms=6.5)),
    'MAP+PL': ('MAP + PL', dict(color='#bcbd22', ls='--', marker='*', ms=8)),
}


def w(per, ps):
    return sum(per[p] * NT[p] for p in ps) / sum(NT[p] for p in ps)


def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_eta():
    B = json.load(open(f'{R}/bench2.json'))
    O = json.load(open(f'{R}/bench2_ours_final.json'))
    etas, xs = ['0.3', '0.5', '0.7', '0.9', '1'], [30, 50, 70, 90, 100]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for ax, sc, title in zip(axes, ['paper', 'rand_p0.5'], ['(a) Fixed outage schedule', '(b) Random outage schedule (p = 0.5)']):
        curves = {k: [] for k in list(STYLE) + ['ours', 'upper']}
        for eta in etas:
            ks = [k for k in B if k.startswith(f'{sc}/eta{eta}/') and k in O]
            aff = lambda k: [p for p in range(7) if B[k]['sched'][p] != 'av']  # noqa: E731
            curves['single'].append(np.mean([w({int(p): v for p, v in B[k]['single']['T1'].items()}, aff(k)) for k in ks]))
            for m in STYLE:
                if m != 'single':
                    curves[m].append(np.mean([w({p: B[k][m]['T1'][str(p)] for p in range(7)}, aff(k)) for k in ks]))
            curves['ours'].append(np.mean([w({p: O[k]['ours_r1']['T1'][str(p)] for p in range(7)}, aff(k)) for k in ks]))
            curves['upper'].append(np.mean([w({p: B[k]['upper']['T1'][str(p)] for p in range(7)}, aff(k)) for k in ks]))
        for m, (lab, st) in STYLE.items():
            ax.plot(xs, curves[m], lw=1.8, label=lab, **st)
        ax.plot(xs, curves['upper'], color='black', lw=1.8, ls='--', label='Upper bound (never missing)')
        ax.plot(xs, curves['ours'], label='Ours', **OURS)
        ax.set_title(title, fontsize=12.5, loc='left')
        ax.set_xticks(xs)
        ax.set_xticklabels([f'{x}%' for x in xs])
        ax.set_xlabel('Missing rate $\\eta$ of the affected species during the outage', fontsize=12)
        ax.set_xlim(26, 104)
    axes[0].set_ylabel('Accuracy on affected species after repair (%)', fontsize=12)
    axes[0].set_ylim(66, 92.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.13), fontsize=10.5, frameon=True, edgecolor='#cccccc')
    fig.tight_layout()
    save(fig, 'fig_eta_curve')


def fig_ablation():
    r = json.load(open(f'{R}/ablation4.json'))
    combos = ['A', 'B', 'C', 'D', 'E', 'F']
    on = {'A': (0, 0, None), 'B': (1, 0, None), 'C': (0, 1, 0), 'D': (0, 1, 1), 'E': (1, 1, 0), 'F': (1, 1, 1)}
    vals, errs = {}, {}
    for eta in ['1', '0.9']:
        per_seed = {}
        for k, x in r.items():
            if f'eta{eta}/' not in k:
                continue
            rows = [(d, NT[int(p)]) for p, d in x['per'].items()]
            per_seed[k] = [sum(d[c] * n for d, n in rows) / sum(n for _, n in rows) for c in combos]
        arr = np.array(list(per_seed.values()))
        pooled = [(d, NT[int(p)]) for k, x in r.items() if f'eta{eta}/' in k for p, d in x['per'].items()]
        vals[eta] = np.array([sum(d[c] * n for d, n in pooled) / sum(n for _, n in pooled) for c in combos])
        errs[eta] = arr.std(0)
    fig = plt.figure(figsize=(7.6, 5.4))
    ax = fig.add_axes([0.12, 0.33, 0.85, 0.62])
    axm = fig.add_axes([0.12, 0.06, 0.85, 0.2], sharex=ax)
    x = np.arange(len(combos))
    bw = 0.36
    for i, (eta, col, lab) in enumerate([('1', '#1f77b4', '$\\eta$ = 100%'), ('0.9', '#ff7f0e', '$\\eta$ = 90%')]):
        xb = x + (i - 0.5) * (bw + 0.03)
        ax.bar(xb, vals[eta] - 70, bw, bottom=70, color=col, label=lab, edgecolor='white', linewidth=1,
               yerr=errs[eta], error_kw=dict(ecolor='#333333', capsize=3, lw=1))
        for xi, v, e in zip(xb, vals[eta], errs[eta]):
            ax.text(xi, v + e + 0.35, f'{v:.1f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylim(70, 91)
    ax.set_ylabel('Accuracy on affected species (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=10.5, frameon=True, edgecolor='#cccccc')
    ax.grid(axis='x', visible=False)
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.tick_params(axis='x', length=0)
    # 模块开关矩阵
    names = ['M1 species-specific adaptation', 'M2 cross-modal recovery', 'M3 Bayesian product fusion']
    cols = ['#2E7D72', '#C0612B', '#6E7F2A']
    for j in range(3):
        for i, c in enumerate(combos):
            v = on[c][j]
            if v is None:
                axm.text(i, 2 - j, 'n/a', ha='center', va='center', fontsize=8.5, color='#888888')
            else:
                axm.scatter(i, 2 - j, s=150, color=cols[j] if v else 'white', edgecolor=cols[j], linewidth=1.6, zorder=3)
    axm.set_yticks([2, 1, 0])
    axm.set_yticklabels(names, fontsize=10)
    axm.set_ylim(-0.6, 2.6)
    axm.set_xticks(x)
    axm.set_xticklabels([f'{c}' + (' (full)' if c == 'F' else '') for c in combos], fontsize=11)
    axm.grid(False)
    for s in ['top', 'right', 'left', 'bottom']:
        axm.spines[s].set_visible(False)
    axm.tick_params(length=0)
    # 让矩阵标签不压图：左边距加大
    ax.set_position([0.34, 0.33, 0.63, 0.62])
    axm.set_position([0.34, 0.06, 0.63, 0.2])
    save(fig, 'fig_ablation')


def fig_gain():
    f = os.path.join(OUT, 'gain_pred.npz')
    if not os.path.exists(f):
        print('gain_pred.npz 不存在，跳过')
        return
    z = np.load(f)
    pred, real, up, s = 100 * z['pred'], 100 * z['real'], 100 * z['up'], z['s']
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    lo, hi = min(pred.min(), real.min(), up.min()) - 1, max(pred.max(), real.max(), up.max()) + 1
    ax.plot([lo, hi], [lo, hi], color='black', ls='--', lw=1.4, label='y = x')
    for mod, col, mk, lab in [('a', '#1f77b4', 'o', 'Video missing (audio teacher)'),
                              ('v', '#ff7f0e', 's', 'Audio missing (video teacher)')]:
        m = s == mod
        ax.scatter(up[m], real[m], s=34, facecolor='none', edgecolor=col, marker=mk, lw=1.1, alpha=0.7)
        ax.scatter(pred[m], real[m], s=46, color=col, marker=mk, edgecolor='white', lw=0.8, label=lab, zorder=3)
    ax.scatter([], [], s=34, facecolor='none', edgecolor='#555555', marker='o', label='Upper bound (no inheritance)')
    r = np.corrcoef(pred, real)[0, 1]
    mae, mae_up = np.abs(pred - real).mean(), np.abs(up - real).mean()
    ax.text(0.03, 0.97, f'Expected gain: r = {r:.2f}, MAE = {mae:.2f}\nUpper bound: MAE = {mae_up:.2f}',
            transform=ax.transAxes, va='top', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#cccccc'))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('Predicted gain before recovery (points)', fontsize=12)
    ax.set_ylabel('Observed gain (points)', fontsize=12)
    ax.legend(loc='lower right', fontsize=9.5, frameon=True, edgecolor='#cccccc')
    fig.tight_layout()
    save(fig, 'fig_gain_prediction')


if __name__ == '__main__':
    fig_eta()
    fig_ablation()
    fig_gain()
    print(sorted(x for x in os.listdir(OUT) if x.endswith('.png')))


def fig_stage_all():
    S = json.load(open(f'{R}/stage_curves.json'))
    B = json.load(open(f'{R}/bench2.json'))
    O = json.load(open(f'{R}/bench2_ours_final.json'))
    ks = [k for k in B if k.startswith('paper/eta1/') and k in O]
    after = {m: np.mean([w({p: B[k][m]['T1'][str(p)] for p in range(7)}, range(7)) for k in ks])
             for m in ['upper', 'blank', 'gen', 'MMIN', 'ShaSpec', 'MAP', 'MMIN+PL', 'ShaSpec+PL', 'MAP+PL']}
    after['ours'] = np.mean([w({p: O[k]['ours_r1']['T1'][str(p)] for p in range(7)}, range(7)) for k in ks])
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    xs = np.arange(1, 8)
    xr = 8.3
    for m, (lab, st) in STYLE.items():
        if m not in S:
            continue
        c = np.mean(S[m], 0)
        ax.plot(xs, c, lw=1.8, label=lab, **st)
        ax.plot([7, xr], [c[-1], after[m]], color=st['color'], lw=1.2, ls=':')
        ax.plot([xr], [after[m]], marker=st['marker'], ms=st['ms'] + 1, color=st['color'], mec='white')
        pl = m + '+PL'
        if pl in after:
            ax.plot([xr + 0.35], [after[pl]], marker=st['marker'], ms=st['ms'] + 1, mfc='white', mec=st['color'], mew=1.5)
    c = np.mean(S['upper'], 0)
    ax.plot(xs, c, color='black', lw=1.8, ls='--', label='Upper bound (never missing)')
    ax.plot([7, xr], [c[-1], after['upper']], color='black', lw=1.2, ls=':')
    ax.plot([xr], [after['upper']], 'k_', ms=14, mew=2)
    c = np.mean(S['ours'], 0)
    ax.plot(xs, c, label='Ours', **OURS)
    ax.plot([7, xr], [c[-1], after['ours']], color=OURS['color'], lw=2.4, ls='-.')
    ax.plot([xr], [after['ours']], marker='P', ms=13, color=OURS['color'], mec='white', zorder=11)
    ax.axvspan(7.55, 8.95, color='#f3f1ec', zorder=0)
    ax.text(xr + 0.17, ax.get_ylim()[0] if False else 77.4, 'after repair\n(filled: base,\nhollow: +PL)', ha='center', fontsize=8.5, color='#555555')
    ax.axvline(2, color='#b23b3b', lw=1, ls=(0, (2, 3)))
    ax.axvline(4, color='#b23b3b', lw=1, ls=(0, (2, 3)))
    ax.text(2.05, 95.6, 'S2: video\noutage', fontsize=8.5, color='#b23b3b', va='top')
    ax.text(4.05, 95.6, 'S4: audio\noutage', fontsize=8.5, color='#b23b3b', va='top')
    ax.set_xticks(list(xs) + [xr + 0.17])
    ax.set_xticklabels([str(x) for x in xs] + ['repair'])
    ax.set_xlim(0.7, 9.0)
    ax.set_ylim(76, 96)
    ax.set_xlabel('Number of learned species', fontsize=12)
    ax.set_ylabel('Accuracy on seen species (%)', fontsize=12)
    ax.legend(loc='lower left', ncol=3, fontsize=9.5, frameon=True, edgecolor='#cccccc')
    fig.tight_layout()
    save(fig, 'fig_stage_all')
