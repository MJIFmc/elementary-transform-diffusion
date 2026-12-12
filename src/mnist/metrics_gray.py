"""灰度生成样本的统一指标与网格图（3D 张量 / 二维扩展 / 基线共用）。"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval_k import get_clf, score, eff_rank
from eval_bp import pair_stats, nn_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def gray_metrics(gen, real, val, data, dev, name):
    """gen/real/val: (N,H,W) float ∈ [0,1]"""
    clf = get_clf(data, dev)
    lab, conf = score(clf, torch.from_numpy(np.ascontiguousarray(gen[:, None], dtype=np.float32)), dev)
    p = np.bincount(lab, minlength=10) / len(lab)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    gd, gm = pair_stats(gen); rd, rm = pair_stats(real)
    dg = nn_dist(gen, real); dv = nn_dist(val, real)
    return {"name": name,
            "gen_density": float(gen.mean()), "real_density": float(real.mean()),
            "pair_diff": gd, "real_pair_diff": rd, "pair_mse": gm, "real_pair_mse": rm,
            "class_entropy_norm": float(ent / np.log(10)), "conf": float(conf.mean()),
            "eff_rank": eff_rank(gen), "real_eff_rank": eff_rank(real),
            "memorization_ratio": float(dv.mean() / (dg.mean() + 1e-9))}

def save_grid(path, real, gen, title_real, title_gen, ncol=10):
    def row(x):
        n = min(ncol, len(x))
        return np.concatenate([x[i] for i in range(n)], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(1 - row(real), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(title_real, fontsize=10); axes[0].axis("off")
    axes[1].imshow(1 - row(gen), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(title_gen, fontsize=10); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

def load_ref(data, kind):
    """返回 (train, val) float ∈ [0,1]。kind: K16 / K256 / bits8"""
    if kind == "bits8":
        d = np.load(os.path.join(ROOT, "data", "bp", f"{data}_ref.npz"))
        return d["train8"].astype(np.float32) / 255.0, d["val8"].astype(np.float32) / 255.0
    K = 16 if kind == "K16" else 256
    d = np.load(os.path.join(ROOT, "data", "k", f"{data}_K{K}.npz"))
    return (d["train_x"].astype(np.float32) / (K - 1), d["val_x"].astype(np.float32) / (K - 1))
