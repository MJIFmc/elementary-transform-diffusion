"""K 值字形评估：密度、多样性、NN 类别熵、记忆比、条件熵估计、网格图。"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def nn_stats(samples, train, train_y):
    """L1 归一化最近邻距离与最近邻标签。samples/train: (N,H,W) 取值 0..K-1。"""
    D, lab = [], []
    T = train.reshape(len(train), -1).astype(np.float32)
    for s in samples:
        d = np.abs(T - s.reshape(1, -1)).mean(1)
        j = int(d.argmin())
        D.append(float(d[j])); lab.append(int(train_y[j]))
    return np.array(D), np.array(lab)

def pair_diff(x, n_pair=3000, seed=7):
    rng = np.random.default_rng(seed); n = len(x)
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair); keep = i != j
    d = (np.abs(x[i[keep]] - x[j[keep]]).reshape(len(i[keep]), -1) > 0).mean(1)
    return float(d.mean()), float(d.std())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(ROOT, "data", "glyphs_k", f"{args.name}_K{args.K}.npz"), allow_pickle=True)
    tr, te = d["train_x"].astype(np.float32), d["test_x"].astype(np.float32)
    tr_y, te_y = d["train_y"], d["test_y"]
    K = args.K
    ck = torch.load(os.path.join(ROOT, "ckpt", f"glyphK_{args.name}_K{K}.pt"), map_location=dev)
    proc = LevelCategoricalProcess(device=dev, H=28, K=K)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1)
    s = proc.sample(model, args.n_gen).cpu().numpy()[:, 0]

    D, lab = nn_stats(s, tr, tr_y)
    Dte, _ = nn_stats(te, tr, tr_y)
    p = np.bincount(lab, minlength=int(tr_y.max()) + 1) / len(lab)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    div_m, div_s = pair_diff(s)
    # 训练 CE 终值（条件熵上界）
    try:
        loss = np.loadtxt(os.path.join(ROOT, "runs", f"loss_glyphK_{args.name}_K{K}.csv"))
        ce_final = float(loss[-1000:].mean())
    except Exception:
        ce_final = None
    r = {
        "name": args.name, "K": K, "classes": int(tr_y.max()) + 1,
        "gen_density": float(s.mean() / (K - 1)), "real_density": float(tr.mean() / (K - 1)),
        "pair_diff": div_m, "pair_diff_std": div_s,
        "class_entropy": ent, "class_entropy_norm": float(ent / np.log(int(tr_y.max()) + 1)),
        "distinct_nn_classes": int(len(np.unique(lab))),
        "gen_nn_l1": float(D.mean()), "test_nn_l1": float(Dte.mean()),
        "memorization_ratio": float(Dte.mean() / (D.mean() + 1e-9)),
        "train_ce": ce_final, "lnK": float(np.log(K)),
        "ce_over_lnK": float(ce_final / np.log(K)) if ce_final else None,
    }
    print(json.dumps(r, ensure_ascii=False, indent=1))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_glyphK_{args.name}_K{K}.json"), "w"), ensure_ascii=False, indent=2)

    # 可视化：用灰度映射显示（值/(K-1)）
    ncol = min(10, len(s) // 10)
    g_gen = s[:ncol * 10].reshape(ncol, 10, 28, 28).transpose(0, 2, 1, 3).reshape(28 * ncol, 280) / (K - 1)
    g_tr = tr[:ncol * 10].reshape(ncol, 10, 28, 28).transpose(0, 2, 1, 3).reshape(28 * ncol, 280) / (K - 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(1 - g_tr, cmap="gray", vmin=0, vmax=1); axes[0].set_title(f"{args.name} K={K} 训练"); axes[0].axis("off")
    axes[1].imshow(1 - g_gen, cmap="gray", vmin=0, vmax=1); axes[1].set_title(f"{args.name} K={K} 生成"); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"summary_glyphK_{args.name}_K{K}.png"), dpi=130); plt.close(fig)
    print("saved runs/summary_glyphK_", args.name, "_K", K, ".png")

if __name__ == "__main__":
    main()
