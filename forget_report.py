"""遗忘率统计（stage_matrix.json）。
a[t][j]：学完第 t 个鱼种后，在鱼种 j 测试集上的准确率（学习过程中，受影响鱼种按缺失状态测试，各方法用自己的缺失处理；上界两路完整）。
平均遗忘 F = 1/(T−1) Σ_{j<T−1} [ max_{j≤t≤T−2} a[t][j] − a[T−1][j] ]（Chaudhry et al., 2018）；分 全部 / 未受影响 / 受影响 鱼种报。
BWT = 1/(T−1) Σ_{j<T−1} ( a[T−1][j] − a[j][j] )（Lopez-Paz & Ranzato, 2017）。"""
import os
import json
import sys
import numpy as np
from paths import RESULTS  # noqa: E402

R = json.load(open(os.path.join(RESULTS, 'stage_matrix.json')))
METH = ['upper', 'blank', 'gen', 'MMIN', 'ShaSpec', 'MAP', 'ours']


def metrics(mat, sched):
    T = len(mat)
    f = {j: max(mat[t][j] for t in range(j, T - 1)) - mat[T - 1][j] for j in range(T - 1)}
    b = {j: mat[T - 1][j] - mat[j][j] for j in range(T - 1)}
    un = [j for j in f if sched[j] == 'av']
    af = [j for j in f if sched[j] != 'av']
    m = lambda d, js: np.mean([d[j] for j in js]) if js else np.nan  # noqa: E731
    return dict(F=m(f, list(f)), F_unaff=m(f, un), F_aff=m(f, af), BWT=m(b, list(b)))


out = {}
for sc in ['paper', 'rand_p0.5']:
    for eta in ['1', '0.5']:
        print(f'\n{sc}  η={eta}')
        print(f'  {"method":10s}{"F":>14s}{"F_unaff":>14s}{"F_aff":>14s}{"BWT":>14s}')
        for m in METH:
            ks = [k for k in R if k.startswith(f'{sc}/eta{eta}/') and k.endswith('/' + m)]
            if not ks:
                continue
            v = [metrics(R[k]['mat'], R[k]['sched']) for k in ks]
            row = {x: (np.nanmean([d[x] for d in v]), np.nanstd([d[x] for d in v])) for x in v[0]}
            out[f'{sc}/eta{eta}/{m}'] = {x: list(y) for x, y in row.items()}
            print(f'  {m:10s}' + ''.join(f'{row[x][0]:8.2f}±{row[x][1]:4.2f}' for x in ['F', 'F_unaff', 'F_aff', 'BWT']) + f'  ({len(ks)})')
json.dump(out, open(os.path.join(RESULTS, 'forget.json'), 'w'), indent=1)
