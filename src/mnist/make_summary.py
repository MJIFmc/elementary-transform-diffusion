"""汇总图：四方案样本网格 + 预注册指标对比。"""
import json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dev = get_device()
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

S = json.load(open(os.path.join(ROOT, "runs", "metrics.json")))
schemes = [("gauss", "S1 高斯扩散"), ("mask", "S2 掩码离散"),
           ("elem", "S3a 初等变换 s=1.0"), ("elem_small", "S3b 初等变换 s=0.05")]

fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 1.15, 0.9, 0.9], hspace=0.35, wspace=0.25)

set_seed(20261207)
for r, (scheme, label) in enumerate(schemes):
    ck = torch.load(os.path.join(ROOT, "ckpt", f"{scheme}.pt"), map_location=dev)
    proc = build_process(scheme, dev)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"])
    set_seed(20261207 + r)                     # 每方案不同采样种子
    s = proc.sample(model, 64).cpu().numpy()
    grid = s.reshape(8, 8, 28, 28).transpose(0, 2, 1, 3).reshape(224, 224)
    ax = fig.add_subplot(gs[r // 2, r % 2])
    ax.imshow(1 - grid, cmap="gray", vmin=0, vmax=1)
    m = S[scheme]
    ax.set_title(f"{label}\n熵/ln10={m['class_entropy_norm']:.2f}  置信={m['mean_conf']:.2f}  "
                 f"像素率={m['pixel_density']:.2f}  多样性={m['diversity_hamming_mean']:.3f}",
                 fontsize=9)
    ax.axis("off")

metrics = [("class_entropy_norm", "类别分布熵（/ln10）", 1.0),
           ("mean_conf", "分类器平均置信度", S["reference"]["real_conf"]),
           ("pixel_density", "二值像素率", S["reference"]["real_pixel_density"]),
           ("diversity_hamming_mean", "样本对 Hamming 多样性", None)]
colors = ["#2b7bba", "#2ca02c", "#d62728", "#ff7f0e"]
for c, (key, name, ref) in enumerate(metrics):
    ax = fig.add_subplot(gs[2 + c // 2, c % 2])
    vals = [S[s][key] for s, _ in schemes]
    bars = ax.bar(range(4), vals, color=colors)
    if ref is not None:
        ax.axhline(ref, color="k", ls="--", lw=1, label="真实数据基准")
        ax.legend(fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["高斯", "掩码", "初等 s=1", "初等 s=.05"], fontsize=8)
    ax.set_title(name, fontsize=9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                ha="center", va="bottom", fontsize=7)
fig.suptitle("MNIST 二值图 × 四种前向过程（同 UNet 骨干，各 12k 步）——掩码离散与高斯扩散正常生成；"
             "随机初等行变换塌缩为单一均值图", fontsize=12)
fig.savefig(os.path.join(ROOT, "runs", "summary.png"), dpi=130, bbox_inches="tight")
print("saved summary.png")
