"""实验 B 汇总：四种共享网络融合结构下，受影响鱼种修好后 / 完整鱼种 / 全部鱼种的准确率（3 seed、两个时间表合并）。
concat 来自 bench2.json + bench2_ours_final.json；其余来自 fusion_arch_{kind}.json。"""
import json
import os

import numpy as np
import torch
from paths import FEATURES, RESULTS  # noqa: E402

R = RESULTS
data = torch.load(FEATURES, weights_only=False)
NT = {p: len(data[p]['test']['y']) for p in range(7)}
METHODS = ['upper', 'blank', 'MMIN', 'ShaSpec', 'MAP', 'ShaSpec+PL', 'ours']
NAME = {'upper': '上界', 'blank': '补空白', 'MMIN': 'MMIN', 'ShaSpec': 'ShaSpec', 'MAP': 'MAP',
        'ShaSpec+PL': 'ShaSpec+伪标签', 'ours': '我们'}


def w(per, ps):
    ps = list(ps)
    return sum(per[p] * NT[p] for p in ps) / sum(NT[p] for p in ps)


def load(kind):
    if kind == 'concat':
        B = json.load(open(f'{R}/bench2.json'))
        O = json.load(open(f'{R}/bench2_ours_final.json'))
        out = {}
        for k in B:
            if k in O and ('/eta1/' in k or '/eta0.5/' in k):
                r = dict(B[k])
                r['ours_r1'] = O[k]['ours_r1']
                out[k] = r
        return out
    f = f'{R}/fusion_arch_{kind}.json'
    return json.load(open(f)) if os.path.exists(f) else {}


def per(r, m):
    key = 'ours_r1' if m == 'ours' else m
    return {p: r[key]['T1'][str(p)] for p in range(7)}


def main():
    kinds = ['concat', 'gated', 'bilinear', 'attention']
    res = {k: load(k) for k in kinds}
    common = set.intersection(*[set(v) for v in res.values() if v])
    for eta in ['1', '0.5']:
        keys = sorted(k for k in common if f'/eta{eta}/' in k)
        print(f'\n==== η = {"100" if eta == "1" else "50"}%   （{len(keys)} 个配置，两个时间表 × 种子）')
        for part, title in [('aff', '受影响鱼种（修好后）'), ('comp', '完整鱼种'), ('all', '全部鱼种')]:
            print(f'  {title}')
            print('    ' + f'{"方法":14s}' + ''.join(f'{k:>11s}' for k in kinds))
            for m in METHODS:
                row = []
                for kd in kinds:
                    vals = []
                    for k in keys:
                        r = res[kd][k]
                        sch = r['sched']
                        ps = {'aff': [p for p in range(7) if sch[p] != 'av'],
                              'comp': [p for p in range(7) if sch[p] == 'av'], 'all': range(7)}[part]
                        vals.append(w(per(r, m), ps))
                    row.append(np.mean(vals))
                print('    ' + f'{NAME[m]:14s}' + ''.join(f'{v:11.2f}' for v in row))
        # 我们 − 最好对比（受影响鱼种）
        print('  受影响鱼种：我们 − 最好对比方法（每种融合结构）')
        for kd in kinds:
            gaps = []
            for k in keys:
                r = res[kd][k]
                aff = [p for p in range(7) if r['sched'][p] != 'av']
                best = max(w(per(r, m), aff) for m in ['blank', 'MMIN', 'ShaSpec', 'MAP', 'ShaSpec+PL'])
                gaps.append(w(per(r, 'ours'), aff) - best)
            gaps = np.array(gaps)
            print(f'    {kd:10s} 平均 {gaps.mean():+.2f}，为正 {int((gaps > 0).sum())}/{len(gaps)}')


if __name__ == '__main__':
    main()
