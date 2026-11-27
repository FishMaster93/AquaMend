"""第三批图：融合方式选择（实验 A + B）与敏感性分析（σ, w）。风格同 make_result_figs.py。"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_result_figs import R, NT, save, STYLE  # noqa: E402
import fusion_arch_report as FR  # noqa: E402

TEAL = '#17becf'


def wmean(rows, m):
    rr = [(d, n) for d, n in rows if m in d]
    return sum(d[m] * n for d, n in rr) / sum(n for _, n in rr), np.array([d['product'] - d[m] for d, _ in rr])


def fig_fusion():
    A = json.load(open(f'{R}/fusion_compare.json'))
    At = json.load(open(f'{R}/fusion_compare_attn.json'))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    # (a) 实验 A：η = 100% 与 90%
    names = [('expert_only', 'Expert only', 'base'), ('maxconf', 'Max-confidence', 'rule'), ('ds', 'Dempster–Shafer', 'rule'),
             ('entropy', 'Entropy-weighted', 'rule'), ('avg', 'Calibrated average', 'rule'),
             ('head_pl', 'MLP head (PL)', 'learn'), ('gate_pl', 'Gate (PL)', 'learn'), ('attn_pl', 'Attention (PL)', 'learn'),
             ('head_lab', 'MLP head (labels)', 'lab'), ('attn_lab', 'Attention (labels)', 'lab'),
             ('product', 'Calibrated product (ours)', 'ours')]
    col = {'base': '#7f7f7f', 'rule': '#1f77b4', 'learn': '#ff7f0e', 'lab': '#9467bd', 'ours': TEAL}
    ax = axes[0]
    y = np.arange(len(names))
    for j, (eta, hatch, off) in enumerate([('1', '', -0.2), ('0.9', '//', 0.2)]):
        rows = [(d, NT[int(p)]) for kk, x in A.items() if f'eta{eta}/' in kk for p, d in x['per'].items()]
        rows_t = [(d, NT[int(p)]) for kk, x in At.items() if f'eta{eta}/' in kk for p, d in x['per'].items()]
        for i, (m, lab, kind) in enumerate(names):
            src = rows_t if m.startswith('attn') else rows
            if not any(m in d for d, _ in src):
                continue
            v, dd = wmean(src, m)
            ax.barh(i + off, v, height=0.38, color=col[kind], alpha=1.0 if j == 0 else 0.55, hatch=hatch,
                    edgecolor='white' if j == 0 else col[kind], lw=0.6)
            ax.text(v + 0.08, i + off, f'{v:.2f}', va='center', fontsize=8.2)
    ax.set_yticks(y); ax.set_yticklabels([n[1] for n in names], fontsize=9.5)
    ax.set_xlim(81, 88.3)
    ax.set_xlabel('Accuracy on affected species after repair (%)')
    ax.set_title('(a) Late fusion of the expert and the recovered branch', loc='left', fontsize=11)
    from matplotlib.patches import Patch
    hs = [Patch(color=col[k], label=l) for k, l in [('rule', 'Rule-based'), ('learn', 'Learned on pseudo-labels'),
                                                    ('lab', 'Learned on true labels (η < 1 only)'), ('ours', 'Ours')]]
    hs += [Patch(facecolor='#999', label='η = 100%'), Patch(facecolor='#ccc', hatch='//', edgecolor='#999', label='η = 90%')]
    ax.legend(handles=hs, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.grid(axis='y', visible=False)
    # (b) 实验 B：共享网络融合头
    ax = axes[1]
    kinds = ['concat', 'gated', 'bilinear', 'attention']
    res = {k: FR.load(k) for k in kinds}
    common = set.intersection(*[set(v) for v in res.values()])
    keys = sorted(k for k in common if '/eta1/' in k)
    meth = [('blank', 'Blank imputation'), ('MMIN', 'MMIN'), ('ShaSpec', 'ShaSpec'), ('MAP', 'MAP'),
            ('ShaSpec+PL', 'ShaSpec + PL'), ('ours', 'Ours'), ('upper', 'Upper bound')]
    x = np.arange(len(kinds))
    wd = 0.115
    for i, (m, lab) in enumerate(meth):
        vals = []
        for kd in kinds:
            vv = []
            for k in keys:
                r = res[kd][k]
                aff = [p for p in range(7) if r['sched'][p] != 'av']
                vv.append(FR.w(FR.per(r, m), aff))
            vals.append(np.mean(vv))
        c = TEAL if m == 'ours' else ('black' if m == 'upper' else STYLE[m][1]['color'])
        ax.bar(x + (i - 3) * wd, vals, wd, color=c, label=lab, edgecolor='white', lw=0.4,
               hatch='..' if m == 'upper' else '', alpha=0.85 if m == 'upper' else 1)
        if m == 'ours':
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 3) * wd, v + 4.2, f'{v:.1f}', ha='center', fontsize=8.5, color='#0b6b73', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none'))
    ax.set_xticks(x); ax.set_xticklabels(['Concat', 'Gated', 'Bilinear', 'Attention'])
    ax.set_ylim(50, 96)
    ax.set_ylabel('Accuracy on affected species after repair (%)')
    ax.set_title('(b) Fusion head of the shared network (η = 100%)', loc='left', fontsize=11)
    ax.legend(fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.13), frameon=False)
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    save(fig, 'fig_fusion_choice')


def fig_sens():
    S = json.load(open(f'{R}/sens.json'))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axes[0]
    sig = [0, 0.1, 0.3, 0.5]
    for eta, c, mk, lab in [('1', TEAL, 'P', 'η = 100%'), ('0.5', '#1f77b4', 'o', 'η = 50%')]:
        rows = [(x, NT[int(p)]) for k, r in S.items() if f'/eta{eta}/' in k for p, x in r['per'].items()]
        mu, se = [], []
        for s in sig:
            m = f's{s:g}'
            v = sum(x[m] * n for x, n in rows) / sum(n for _, n in rows)
            dd = np.array([x[m] - x['s0.3'] for x, _ in rows])
            mu.append(v); se.append(dd.std(ddof=1) / np.sqrt(len(dd)))
        ax.errorbar(sig, mu, yerr=se, color=c, marker=mk, ms=9, lw=2.4, capsize=4, label=lab)
        for s, v in zip(sig, mu):
            ax.text(s + 0.012, v + 0.2, f'{v:.2f}', ha='left', fontsize=8.5, color=c, bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none'))
    ax.axvline(0.3, color='#bbb', ls=':', lw=1.2, zorder=0)
    ax.text(0.305, 85.6, 'default', fontsize=8.5, color='#666')
    ax.set_xticks(sig); ax.set_xlim(-0.04, 0.58)
    ax.set_ylim(85.5, 89.8)
    ax.set_xlabel('Std of Gaussian input noise for the student, σ')
    ax.set_ylabel('Accuracy on affected species after repair (%)')
    ax.set_title('(a) Noise strength σ (w proportional)', loc='left', fontsize=11)
    ax.legend(fontsize=9, loc='center right')
    ax = axes[1]
    rows = [(x, NT[int(p)]) for k, r in S.items() if '/eta0.5/' in k for p, x in r['per'].items()]
    ms = [('expert_only', 'Expert only\n(no recovery)', '#7f7f7f'), ('w0', 'w = 0', '#ff7f0e'),
          ('s0.3', 'w = min(1, |L|/|U|)\n(default)', TEAL), ('w1', 'w = 1', '#1f77b4')]
    for i, (m, lab, c) in enumerate(ms):
        v = sum(x[m] * n for x, n in rows) / sum(n for _, n in rows)
        ax.bar(i, v, 0.62, color=c, edgecolor='white')
        ax.text(i, v + 0.15, f'{v:.2f}', ha='center', fontsize=9, fontweight='bold' if m == 's0.3' else None)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([m[1] for m in ms], fontsize=8.8)
    ax.set_ylim(80, 90.5)
    ax.set_title('(b) Weight w of labelled complete clips (η = 50%, σ = 0.3)', loc='left', fontsize=11)
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    save(fig, 'fig_sensitivity')


if __name__ == '__main__':
    fig_fusion()
    fig_sens()
