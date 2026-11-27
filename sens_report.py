"""汇总 sens.json：按测试样本数加权的受影响鱼种 T1 准确率，及相对默认（σ=0.3, w=prop）的配对差。"""
import os
import json
import numpy as np
import torch
from scipy import stats
from paths import FEATURES, RESULTS  # noqa: E402

d = torch.load(FEATURES, weights_only=False)
NT = {p: len(d[p]['test']['y']) for p in range(7)}
R = json.load(open(os.path.join(RESULTS, 'sens.json')))
for eta in ['1', '0.5']:
    rows = [(x, NT[int(p)]) for k, r in R.items() if f'/eta{eta}/' in k for p, x in r['per'].items()]
    if not rows:
        continue
    print(f'\nη={eta}  （{len(rows)} 个受影响鱼种实例）')
    for m in ['expert_only', 's0', 's0.1', 's0.3', 's0.5', 'w0', 'w1']:
        rr = [(x, n) for x, n in rows if m in x]
        if not rr:
            continue
        v = sum(x[m] * n for x, n in rr) / sum(n for _, n in rr)
        stu = np.mean([x[m + '_stu'] for x, _ in rr]) if m + '_stu' in rr[0][0] else float('nan')
        dd = np.array([x[m] - x['s0.3'] for x, _ in rr])
        p = stats.ttest_1samp(dd, 0).pvalue if m != 's0.3' else float('nan')
        print(f'  {m:12s} 融合 {v:6.2f}  学生伪标签 {stu:6.2f}  相对默认 {dd.mean():+.2f}（{int((dd > 0).sum())}/{len(dd)} 为正，p={p:.2g}）')
