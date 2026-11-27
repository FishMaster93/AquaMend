"""第 2 批图：混淆矩阵、t-SNE、逐阶段准确率、伪标签与共同错误分解。"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import RESULTS, FIGS  # noqa: E402
OUT = FIGS
os.makedirs(OUT, exist_ok=True)
R = RESULTS
plt.rcParams.update({'font.size': 11, 'axes.grid': True, 'grid.linestyle': (0, (4, 3)), 'grid.color': '#d0d0d0',
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'savefig.dpi': 300, 'pdf.fonttype': 42})
LEVELS = ['None', 'Weak', 'Medium', 'Strong']
OURS_C = '#17becf'
V = torch.load(f'{R}/vis_collect.pt', weights_only=False)


def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', name)


def cm(y, p):
    M = np.zeros((4, 4))
    for a, b in zip(y, p):
        M[a, b] += 1
    return M / M.sum(1, keepdims=True)


def fig_confusion():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2))
    for row, (k, title) in enumerate([(1, 'S2 (video missing, audio teacher)'), (3, 'S4 (audio missing, video teacher)')]):
        y = np.concatenate([V[s]['pred'][k]['y'].numpy() for s in V])
        pe = np.concatenate([V[s]['pred'][k]['expert'].numpy() for s in V])
        po = np.concatenate([V[s]['pred'][k]['ours'].numpy() for s in V])
        Me, Mo = cm(y, pe), cm(y, po)
        for j, (M, nm, cmap) in enumerate([(Me, 'Unimodal expert (before recovery)', 'Blues'),
                                           (Mo, 'Ours (after recovery)', 'Blues'), (Mo - Me, 'Difference (Ours − expert)', 'RdBu')]):
            ax = axes[row, j]
            vmax = 1 if j < 2 else max(0.15, np.abs(Mo - Me).max())
            ax.imshow(M, cmap=cmap, vmin=0 if j < 2 else -vmax, vmax=vmax)
            for i_ in range(4):
                for j_ in range(4):
                    v = M[i_, j_]
                    txt = f'{100 * v:.1f}' if j < 2 else f'{100 * v:+.1f}'
                    col = 'white' if (j < 2 and v > 0.55) else 'black'
                    ax.text(j_, i_, txt, ha='center', va='center', fontsize=10, color=col)
            ax.set_xticks(range(4)); ax.set_yticks(range(4))
            ax.set_xticklabels(LEVELS, fontsize=9.5); ax.set_yticklabels(LEVELS, fontsize=9.5)
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(f'{title}\nTrue', fontsize=10.5)
            if row == 1:
                ax.set_xlabel('Predicted')
            acc = 100 * np.mean((pe if j == 0 else po) == y)
            ax.set_title(nm + (f'\nacc = {acc:.1f}%' if j < 2 else f'\n$\\Delta$acc = {100 * (np.mean(po == y) - np.mean(pe == y)):+.1f}'),
                         fontsize=10.5)
    fig.tight_layout()
    save(fig, 'fig_confusion')


def fig_tsne():
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2))
    cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for row, k in enumerate([1, 3]):
        F = V[42]['feat'][k]
        y = F['y'].numpy()
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y), min(1200, len(y)), replace=False)
        for j, key in enumerate(['before', 'after']):
            X = F[key].numpy()[idx]
            Z = TSNE(n_components=2, perplexity=35, init='pca', random_state=0).fit_transform(X)
            sil = silhouette_score(X, y[idx])
            ax = axes[row, j]
            for c in range(4):
                m = y[idx] == c
                ax.scatter(Z[m, 0], Z[m, 1], s=9, color=cols[c], alpha=0.75, label=LEVELS[c], edgecolor='none')
            mod = 'video' if F['mod'] == 'v' else 'audio'
            stage = 'shared branch, before recovery' if key == 'before' else 'student, after recovery'
            ax.set_title(f'S{k + 1} recovered {mod}: {stage}\nsilhouette = {sil:.3f}', fontsize=10.5)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, markerscale=2.5, fontsize=10.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, 'fig_tsne')


def fig_stage():
    seeds = sorted(V)
    T = 7
    M = np.full((len(seeds), T, T), np.nan)
    for i, s in enumerate(seeds):
        for t, accs in enumerate(V[s]['stage']):
            for q, a in accs.items():
                M[i, t, int(q)] = a
    Mm = np.nanmean(M, 0)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    im = ax.imshow(np.ma.masked_invalid(Mm), cmap='viridis', vmin=60, vmax=95)
    for t in range(T):
        for q in range(t + 1):
            ax.text(q, t, f'{Mm[t, q]:.1f}', ha='center', va='center', fontsize=8.5,
                    color='white' if Mm[t, q] < 80 else 'black')
    sched = V[seeds[0]]['sched']
    ax.set_xticks(range(T)); ax.set_xticklabels([f'S{q + 1}' + ('*' if sched[q] != 'av' else '') for q in range(T)])
    ax.set_yticks(range(T)); ax.set_yticklabels([f'after S{t + 1}' for t in range(T)])
    ax.set_title('(a) Shared network: accuracy on each seen species (%)\n* affected species (judged by its available modality)',
                 fontsize=10.5, loc='left')
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[1]
    avg = [np.mean([np.nanmean(M[i, t, :t + 1]) for i in range(len(seeds))]) for t in range(T)]
    sd = [np.std([np.nanmean(M[i, t, :t + 1]) for i in range(len(seeds))]) for t in range(T)]
    ax.errorbar(range(1, T + 1), avg, yerr=sd, color='#1f77b4', marker='o', lw=2, capsize=3,
                label='During learning (affected species: available modality)')
    # 修复后：受影响鱼种换成我们的结果
    after = []
    for s in seeds:
        accs = dict(V[s]['stage'][-1])
        for k, d in V[s]['pred'].items():
            accs[k] = 100 * (d['ours'] == d['y']).float().mean().item()
        after.append(np.mean(list(accs.values())))
    ax.errorbar([T + 0.6], [np.mean(after)], yerr=[np.std(after)], color=OURS_C, marker='P', ms=12, capsize=3, lw=0,
                elinewidth=2, label='After repair + recovery (Ours)')
    ax.annotate('', xy=(T + 0.55, np.mean(after)), xytext=(T + 0.05, avg[-1]),
                arrowprops=dict(arrowstyle='-|>', color=OURS_C, lw=1.6))
    ax.set_xticks(list(range(1, T + 1)) + [T + 0.6])
    ax.set_xticklabels([str(t) for t in range(1, T + 1)] + ['repair'])
    ax.set_xlabel('Number of learned species')
    ax.set_ylabel('Mean accuracy on seen species (%)')
    ax.set_title('(b) Average over seen species (fixed schedule, $\\eta$ = 100%)', fontsize=10.5, loc='left')
    ax.legend(fontsize=9.5, loc='upper right', frameon=True, edgecolor='#cccccc')
    fig.tight_layout()
    save(fig, 'fig_stage')


def fig_pseudo():
    res = json.load(open(f'{R}/deinherit_full.json'))
    rows = {'a': [], 'v': []}
    for key, r in res.items():
        for p, d in r['per'].items():
            rows[r['sched'][int(p)]].append(d)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax = axes[0]
    groups = [('a', 'Video missing\n(audio teacher)'), ('v', 'Audio missing\n(video teacher)')]
    x = np.arange(2)
    items = [('teacher_U', 'Teacher (expert, on $\\mathcal{D}_U$)', '#7f7f7f'),
             ('class', 'Recovered branch, pseudo-labels', OURS_C),
             ('oracle', 'Recovered branch, true labels (ceiling)', '#2ca02c')]
    for i, (key, lab, col) in enumerate(items):
        vals, errs = [], []
        for mod, _ in groups:
            v = [d[key] if key == 'teacher_U' else d[key]['student_oof'] for d in rows[mod]]
            vals.append(np.mean(v)); errs.append(np.std(v))
        xb = x - 0.27 + 0.27 * i
        ax.bar(xb, vals, 0.25, color=col, label=lab, edgecolor='white', yerr=errs, error_kw=dict(capsize=3, lw=1))
        for xi, v_, e in zip(xb, vals, errs):
            ax.text(xi, v_ + e + 0.5, f'{v_:.1f}', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylim(60, 95); ax.set_ylabel('Accuracy on unlabeled data (%)')
    ax.set_title('(a) Teacher vs. student', fontsize=11, loc='left')
    ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=True, edgecolor='#cccccc')
    ax.grid(axis='x', visible=False)
    ax = axes[1]
    for i, (mod, lab) in enumerate(groups):
        struct = np.mean([d['oracle']['copy_rate'] for d in rows[mod]])
        inher = np.mean([d['class']['copy_rate'] - d['oracle']['copy_rate'] for d in rows[mod]])
        ax.barh(i, struct, 0.5, color='#bbbbbb', label='Structural (shared hard samples)' if i == 0 else None)
        ax.barh(i, inher, 0.5, left=struct, color='#d62728', label='Inherited from pseudo-labels' if i == 0 else None)
        ax.text(struct / 2, i, f'{struct:.1f}%', ha='center', va='center', fontsize=10)
        ax.text(struct + inher + 0.6, i, f'+{inher:.1f}%', va='center', fontsize=10, color='#d62728')
    ax.set_yticks([0, 1]); ax.set_yticklabels([g[1] for g in groups])
    ax.set_xlabel('Student repeats the teacher\'s wrong label (% of teacher errors)')
    ax.set_xlim(0, 50)
    ax.set_title('(b) Decomposition of shared errors', fontsize=11, loc='left')
    ax.legend(fontsize=9.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=True, edgecolor='#cccccc')
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    save(fig, 'fig_pseudo')


if __name__ == '__main__':
    for n in (sys.argv[1:] or ['confusion', 'tsne', 'stage', 'pseudo']):
        globals()[f'fig_{n}']()
