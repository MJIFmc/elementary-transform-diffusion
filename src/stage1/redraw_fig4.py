"""只重画图 4（从 summary.json 读取，不重跑实验）。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(OUT, "summary.json")))
R2, SD = S["R2"], S["spectrum_distance"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
styles = {"row": ("o-", "初等行变换（步长 1）"), "orth": ("s--", "正交变换（大角度）"),
          "orth_small": ("d-.", "正交变换（微角度 ≈0.7°）"), "lin": ("^:", "线性扩散（横轴 t×1000）")}
for k, (st, lb) in styles.items():
    xs = [a * 1000 if k == "lin" else a for a, _ in R2[k]]
    axes[0].plot(xs, [b for _, b in R2[k]], st, label=lb)
    xs = [a * 1000 if k == "lin" else a for a, _ in SD[k]]
    axes[1].plot(xs, [b for _, b in SD[k]], st, label=lb)
axes[0].axhline(0, color="gray", lw=0.8)
axes[0].axhline(R2["pure_noise"][0][1], color="red", lw=0.8, ls="--", label="纯噪声基线（≤0 即信息为零）")
axes[0].set_xscale("symlog", linthresh=1); axes[0].set_xlim(0.5, None)
axes[0].set_xlabel("加噪步数 t（线性扩散为 t×1000）")
axes[0].set_ylabel("线性 MMSE 测试集 R²（从加噪图恢复原图）")
axes[0].set_title("还剩多少信息"); axes[0].legend(fontsize=8)
axes[1].axhline(SD["data"][0][1], color="k", lw=1, ls="--", label="原始数据的谱距离")
axes[1].axhline(0, color="gray", lw=0.8)
axes[1].set_xscale("symlog", linthresh=1); axes[1].set_xlim(0.5, None)
axes[1].set_xlabel("加噪步数 t（线性扩散为 t×1000）")
axes[1].set_ylabel("数据集谱与高斯参考谱的相对距离（0 = 通用先验）")
axes[1].set_title("先验被简化了多少"); axes[1].legend(fontsize=8)
fig.suptitle("图4  16×16 二值随机图形数据集（N=3000）：变换类过程要么瞬间丢失信息，要么永远不简化先验；线性扩散两者兼得", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_r2.png"), dpi=130); plt.close(fig)
print("ok")
