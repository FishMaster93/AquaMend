"""
实验 B：共享网络的融合结构对比。把所有方法（我们、补空白、MMIN、ShaSpec、MAP、上界）的融合头统一替换为：
  concat    : 拼接 + 线性层（原设置）
  gated     : 门控融合  g = σ(W[z_a; z_v])，z = g⊙z_a + (1−g)⊙z_v → 线性层
  bilinear  : 低秩双线性（MFB 式） z = (U z_a) ⊙ (V z_v)，sum-pool + 符号平方根 + L2 → 线性层
  attention : 两个 token（加模态嵌入）做一层多头自注意力 + 前馈，平均 → 线性层
输入统一为 [z_a; z_v]（各 256 维），接口与原融合头相同。复用 bench2.run_all（所有方法带物种适配；我们用最终方法）。
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import bench as B
import bench2 as B2
import s5_baselines as S5
import theory as TH
import framework as FW
import s7_light as L
from framework import DEV, load_all
from common import C
from s2_missing import schedule
from paths import RESULTS  # noqa: E402

D = 256


class Gated(nn.Module):
    def __init__(self, out=C):
        super().__init__()
        self.g = nn.Linear(2 * D, D)
        self.o = nn.Linear(D, out)

    def forward(self, x):
        za, zv = x[:, :D], x[:, D:]
        g = torch.sigmoid(self.g(x))
        return self.o(g * za + (1 - g) * zv)


class Bilinear(nn.Module):
    def __init__(self, out=C, k=4, o=128):
        super().__init__()
        self.k, self.od = k, o
        self.u = nn.Linear(D, k * o)
        self.v = nn.Linear(D, k * o)
        self.o = nn.Linear(o, out)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        za, zv = x[:, :D], x[:, D:]
        z = self.drop(self.u(za) * self.v(zv)).view(-1, self.od, self.k).sum(2)
        z = torch.sign(z) * torch.sqrt(z.abs() + 1e-8)
        return self.o(F.normalize(z, dim=1))


class Attention(nn.Module):
    def __init__(self, out=C, heads=4):
        super().__init__()
        self.emb = nn.Parameter(torch.zeros(2, D))
        self.att = nn.MultiheadAttention(D, heads, batch_first=True, dropout=0.1)
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.o = nn.Linear(D, out)

    def forward(self, x):
        t = torch.stack([x[:, :D], x[:, D:]], 1) + self.emb[None]
        h = self.ln1(t + self.att(t, t, t, need_weights=False)[0])
        h = self.ln2(h + self.ff(h))
        return self.o(h.mean(1))


HEADS = {'gated': Gated, 'bilinear': Bilinear, 'attention': Attention}


def patch(kind):
    """把各模型构造函数包一层：构造后替换融合头。"""
    if kind == 'concat':
        return
    H = HEADS[kind]

    def wrap_fusion(cls):
        class W(cls):
            def __init__(self, mods='av'):
                super().__init__(mods)
                if mods == 'av':
                    self.h['av'] = H()
        W.__name__ = cls.__name__
        return W
    B2.FusionNet = B.FusionNet = FW.FusionNet = wrap_fusion(FW.FusionNet)
    newSS = wrap_fusion(L.FusionNetSS)
    TH.FusionNetSS = newSS
    for nm, cls in list(S5.METHODS.items()):
        class P(cls):
            def __init__(self):
                super().__init__()
                self.h = H()
        P.__name__ = nm
        S5.METHODS[nm] = P


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--fusion', required=True)
    pa.add_argument('--schedules', default='paper,rand_p0.5')
    pa.add_argument('--etas', default='1.0,0.5')
    pa.add_argument('--seeds', default='42,43,44')
    pa.add_argument('--methods', default='upper,blank,MMIN,ShaSpec,MAP,ours')
    pa.add_argument('--out', default='')
    a0 = pa.parse_args()
    out = a0.out or f'{RESULTS}/fusion_arch_{a0.fusion}.json'
    patch(a0.fusion)
    args = argparse.Namespace(epochs=30, bs=256, lr=1e-3, wd=1e-4, mem=400, drop=0.0, kd=1.0, kd_cl=1.0, kd_st=1.0,
                              rhos=[1.0], st_epochs=50, st_lr=5e-4, aug=1, tau_o='1', use_lab=1, lab_w='prop', plain=1)
    data = load_all()
    res = json.load(open(out)) if os.path.exists(out) else {}
    for sc in a0.schedules.split(','):
        for eta in map(float, a0.etas.split(',')):
            for seed in map(int, a0.seeds.split(',')):
                key = f'{sc}/eta{eta:g}/{seed}'
                if key in res:
                    continue
                sched = schedule(sc, seed)
                task = B.make_task(data, sched, eta, 0.5, seed)
                res[key] = dict(sched=sched, **B2.run_all(data, task, sched, seed, args, a0.methods.split(',')))
                json.dump(res, open(out, 'w'))
                torch.cuda.empty_cache()
                print(f'done {a0.fusion} {key}', flush=True)


if __name__ == '__main__':
    main()
