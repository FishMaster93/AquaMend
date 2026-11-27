"""
Shared utilities: loading the aligned audio-visual features, the "blank" features of a missing modality,
and the random-projection helper used by the generative baseline.

One phase = one species (7 phases, 4 feeding-intensity classes each).
"""
import os

import torch
import torch.nn.functional as F

from paths import FEATURES, BLANK

N_PHASE, C = 7, 4
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_all(path=FEATURES):
    """Return data[phase][split] = dict(a, v, y) on DEV.

    The file at `path` (default: $AQUAMEND_FEATURES or data/features.pt) must hold
    {phase: {'train'|'val'|'test': {'a': FloatTensor[N, 1024], 'v': FloatTensor[N, 1024], 'y': LongTensor[N]}}}
    with the audio and video features of each clip aligned row by row.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f'Feature file not found: {path}. See README, "Data format".')
    data = torch.load(path, weights_only=False)
    for ph in data:
        for sp in data[ph]:
            data[ph][sp] = {k: t.to(DEV) for k, t in data[ph][sp].items()}
    return data


_BLANK = {}


def blank(mod):
    """Feature of a missing modality: a black video / silent audio clip passed through the frozen encoder.
    The same constant vector for every clip (assets/blank_features.pt)."""
    if mod not in _BLANK:
        _BLANK[mod] = torch.load(BLANK, weights_only=False)[mod].float().to(DEV)
    return _BLANK[mod]


def blank_like(mod, x):
    return blank(mod)[None].expand(len(x), -1).clone()


class RP:
    """固定随机投影 + ReLU + 偏置列。"""

    def __init__(self, in_dim, D=4096, seed=0):
        g = torch.Generator().manual_seed(seed)
        w = torch.empty(in_dim, D)
        torch.nn.init.kaiming_normal_(w, generator=g)
        self.w = w.to(DEV)

    def __call__(self, x):
        h = torch.relu(x @ self.w)
        return torch.cat([h, torch.ones(len(h), 1, device=DEV)], 1)


def ridge_fit(X, Y, lam):
    A = X.T @ X
    return torch.linalg.solve(A + lam * torch.eye(len(A), device=DEV), X.T @ Y)


def standardize(tr, *others):
    mu, sd = tr.mean(0, keepdim=True), tr.std(0, keepdim=True).clamp_min(1e-6)
    return [(t - mu) / sd for t in (tr, *others)]


LAMS = [1, 10, 100, 1000, 1e4]


def per_species_ridge(feats, data, D=4096, seed=0, lams=LAMS, return_logits=False):
    """每个 phase 独立一个 4 类 ridge 头（oracle 物种）。feats(ph, split) -> (N, d) 张量。
    λ 在所有 phase 合并的 val 上统一选。返回 dict(acc_per_phase, acc_all, lam)。"""
    d = feats(0, 'train').shape[1]
    rp = RP(d, D, seed)
    cache = {}
    for ph in range(N_PHASE):
        tr, va, te = feats(ph, 'train'), feats(ph, 'val'), feats(ph, 'test')
        tr, va, te = standardize(tr, va, te)
        Xtr = rp(tr)
        A = Xtr.T @ Xtr
        B = Xtr.T @ F.one_hot(data[ph]['train']['y'], C).float()
        cache[ph] = (A, B, rp(va), rp(te))
    best = None
    for lam in lams:
        corr = n = 0
        for ph, (A, B, Xva, _) in cache.items():
            W = torch.linalg.solve(A + lam * torch.eye(len(A), device=DEV), B)
            corr += ((Xva @ W).argmax(1) == data[ph]['val']['y']).sum().item()
            n += len(Xva)
        if best is None or corr / n > best[1]:
            best = (lam, corr / n)
    lam = best[0]
    accs, logits, corr, n = {}, {}, 0, 0
    for ph, (A, B, _, Xte) in cache.items():
        W = torch.linalg.solve(A + lam * torch.eye(len(A), device=DEV), B)
        lo = Xte @ W
        c = (lo.argmax(1) == data[ph]['test']['y']).sum().item()
        accs[ph] = 100 * c / len(Xte)
        logits[ph] = lo
        corr += c
        n += len(Xte)
    out = dict(acc_per_phase=accs, acc_all=100 * corr / n, lam=lam)
    if return_logits:
        out['logits'] = logits
    return out


def fmt(res):
    pp = ' '.join(f'{res["acc_per_phase"][p]:5.1f}' for p in range(N_PHASE))
    return f'all {res["acc_all"]:6.2f} | per-phase {pp} | lam {res["lam"]:g}'
