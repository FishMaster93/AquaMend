"""Table 3：两个时间表 × 各 η，各方法受影响 / 未受影响 / 全部鱼种准确率（T1 修好后），及受影响鱼种 T2（一直缺失）。
按测试样本数加权，3 seed 均值 ± 标准差。输出 results/table3.json 与 markdown。"""
import json
import numpy as np
import torch
from paths import FEATURES, RESULTS  # noqa: E402

R = RESULTS
d = torch.load(FEATURES, weights_only=False)
NT = {p: len(d[p]['test']['y']) for p in range(7)}
Bm = json.load(open(f'{R}/bench2.json'))
O = json.load(open(f'{R}/bench2_ours_final.json'))
M = ['single', 'blank', 'gen', 'MMIN', 'MMIN+PL', 'ShaSpec', 'ShaSpec+PL', 'MAP', 'MAP+PL', 'ours', 'upper']


def w(per, ps):
    if any(str(p) not in per for p in ps):
        return float("nan")
    return sum(per[str(p)] * NT[p] for p in ps) / sum(NT[p] for p in ps)


out = {}
lines = []
for sc in ['paper', 'rand_p0.5']:
    etas = sorted({k.split('/')[1][3:] for k in Bm if k.startswith(sc + '/')}, key=float, reverse=True)
    for eta in etas:
        keys = [k for k in Bm if k.startswith(f'{sc}/eta{eta}/') and k in O]
        if not keys:
            continue
        lines.append(f'\n### {sc}  η={float(eta)*100:g}%  （{len(keys)} seed）')
        lines.append('| 方法 | Acc_aff T1 | Acc_aff T2 | Acc_unaff | Acc_all |')
        lines.append('|---|---|---|---|---|')
        for m in M:
            vals = []
            for k in keys:
                r = O[k]['ours_r1'] if m == 'ours' else Bm[k][m]
                s = Bm[k]['sched']
                aff = [p for p in range(7) if s[p] != 'av']
                un = [p for p in range(7) if s[p] == 'av']
                vals.append([w(r['T1'], aff), w(r['T2'], aff), w(r['T1'], un), w(r['T1'], range(7))])
            v = np.array(vals)
            mu, sd = v.mean(0), v.std(0)
            out[f'{sc}/eta{eta}/{m}'] = {'mean': mu.tolist(), 'std': sd.tolist()}
            lines.append(f'| {m} | ' + ' | '.join('—' if np.isnan(a) else f'{a:.2f} ± {b:.2f}' for a, b in zip(mu, sd)) + ' |')
json.dump(out, open(f'{R}/table3.json', 'w'), indent=1)
open(f'{R}/table3.md', 'w').write('\n'.join(lines))
print('\n'.join(lines))
