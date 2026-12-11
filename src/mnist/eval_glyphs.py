"""字形数据集评估：像素密度、多样性、最近邻记忆比、类别熵、秩、网格图。

命名约定：生成的「类别」由最近邻训练样本的字形标签给出（无需再训分类器）。
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def nn_stats(samples, train, train_y):
    """每个样本到最近训练图的 Hamming 距离与最近邻标签。"""
    D, lab = [], []
    T = train.reshape(len(train), -1).astype(np.float32)
    for s in samples:
        d = (T != s.reshape(1, -1)).mean(1)
        j = int(d.argmin())
        D.append(float(d[j])); lab.append(int(train_y[j]))
    return np.array(D), np.array(lab)

def pair_hamming(x, n_pair=3000, seed=7):
    rng = np.random.default_rng(seed); n = len(x)
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair); keep = i != j
    d = (x[i[keep]].reshape(len(i[keep]), -1) != x[j[keep]].reshape(len(j[keep]), -1)).mean(1)
    return float(d.mean()), float(d.std())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(ROOT, "data", "glyphs", f"{args.name}.npz"), allow_pickle=True)
    tr, te = d["train_x"].astype(np.float32), d["test_x"].astype(np.float32)
    tr_y, te_y = d["train_y"], d["test_y"]
    ink = d["ink"]
    ck = torch.load(os.path.join(ROOT, "ckpt", f"glyph_{args.name}_rowA.pt"), map_location=dev)
    proc = build_process("rowA", dev)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1)
    s = proc.sample(model, args.n_gen).cpu().numpy()[:, 0]

    D, lab = nn_stats(s, tr, tr_y)
    Dte, _ = nn_stats(te, tr, tr_y)
    p = np.bincount(lab, minlength=int(tr_y.max()) + 1) / len(lab)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    div_m, div_s = pair_hamming(s)
    r = {
        "name": args.name, "n_gen": int(len(s)), "n_train": int(len(tr)),
        "classes": int(tr_y.max()) + 1, "ink_mean": float(ink.mean()),
        "gen_density": float(s.mean()), "real_density": float(tr.mean()),
        "gen_pair_hamming": div_m, "gen_pair_hamming_std": div_s,
        "gen_class_entropy": ent, "gen_class_entropy_norm": float(ent / np.log(int(tr_y.max()) + 1)),
        "distinct_nn_classes": int(len(np.unique(lab))),
        "gen_nn_hamming": float(D.mean()), "test_nn_hamming": float(Dte.mean()),
        "memorization_ratio": float(Dte.mean() / (D.mean() + 1e-9)),
        "gen_rank_mean": float(np.mean([np.linalg.matrix_rank(a) for a in s])),
    }
    print(json.dumps(r, ensure_ascii=False, indent=1))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_glyph_{args.name}.json"), "w"), ensure_ascii=False, indent=2)

    n_show = min(100, len(s)); ncol = n_show // 10
    grid = s[:ncol * 10].reshape(ncol, 10, 28, 28).transpose(0, 2, 1, 3).reshape(28 * ncol, 280)
    grid_r = tr[:ncol * 10].reshape(ncol, 10, 28, 28).transpose(0, 2, 1, 3).reshape(28 * ncol, 280)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(1 - grid_r, cmap="gray", vmin=0, vmax=1); axes[0].set_title(f"{args.name} 训练样本"); axes[0].axis("off")
    axes[1].imshow(1 - grid, cmap="gray", vmin=0, vmax=1); axes[1].set_title(f"{args.name} 生成样本"); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"summary_glyph_{args.name}.png"), dpi=130); plt.close(fig)
    print("saved runs/summary_glyph_", args.name, ".png")

if __name__ == "__main__":
    main()
