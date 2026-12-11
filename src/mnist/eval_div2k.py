"""DIV2K 100 图记忆测试评估：生成 vs 最近训练图距离，判断记忆 or 均值化。

用 train_cifar_gray.py --npz data/div2k_gray32.npz 训练后：
  python eval_div2k.py --scheme grayA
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
from data_cifar import rank_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def nn_dist(samples, train):
    """每个生成样本到最近训练图（逐像素 MSE）的距离。samples/train: (N,H,W)。"""
    D = []
    for s in samples:
        d = ((train - s) ** 2).reshape(len(train), -1).mean(1)
        D.append(float(d.min()))
    return np.array(D)

def pair_mse(x, n_pair=2000, seed=8):
    rng = np.random.default_rng(seed); n = len(x)
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair); keep = i != j
    d = ((x[i[keep]] - x[j[keep]]) ** 2).reshape(keep.sum(), -1).mean(1)
    return float(d.mean()), float(d.std())

def eff_rank(imgs, sample=100, seed=3):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), min(sample, len(imgs)), replace=False)
    eff = []
    for i in idx:
        sv = np.linalg.svd(imgs[i], compute_uv=False)
        p = sv / (sv.sum() + 1e-12); p = p[p > 1e-12]
        eff.append(float(np.exp(-(p * np.log(p)).sum())))
    return float(np.mean(eff)), float(np.std(eff))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="grayA", choices=["grayA", "grayA256"])
    ap.add_argument("--n_gen", type=int, default=200)
    ap.add_argument("--npz", default="data/div2k_gray32.npz")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tag", default="div2k")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(ROOT, args.npz) if not os.path.isabs(args.npz) else args.npz)
    tr = d["train_x"].astype(np.float32) / 255; te = d["test_x"].astype(np.float32) / 255
    ck_path = args.ckpt or os.path.join(ROOT, "ckpt", f"cifar_{args.scheme}_{args.tag}.pt")
    ck = torch.load(ck_path, map_location=dev)
    proc = build_process(args.scheme, dev, H=32)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1)
    samples = proc.sample(model, args.n_gen).cpu().numpy()[:, 0]

    dn_gen = nn_dist(samples, tr)
    dn_te = nn_dist(te, tr)
    r = {
        "n_train": int(len(tr)), "n_gen": int(len(samples)),
        "gen_mean": float(samples.mean()), "gen_std": float(samples.std()),
        "real_mean": float(tr.mean()), "real_std": float(tr.std()),
        "gen_pair_mse": pair_mse(samples),
        "real_pair_mse": pair_mse(tr, seed=9),
        "gen_eff_rank": eff_rank(samples),
        "real_eff_rank": eff_rank(tr),
        "gen_nn_to_train_mean": float(dn_gen.mean()),
        "test_nn_to_train_mean": float(dn_te.mean()),
        "memorization_ratio": float(dn_te.mean() / (dn_gen.mean() + 1e-12)),
        "gen_rank_by_tol": rank_stats(samples, sample=100),
        "real_rank_by_tol": rank_stats(tr, sample=100),
    }
    print(json.dumps(r, ensure_ascii=False, indent=1))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_{args.tag}_{args.scheme}.json"), "w"), ensure_ascii=False, indent=1)

    n_show = min(100, len(tr), len(samples))
    ncol = n_show // 10
    grid_r = tr[:ncol * 10].reshape(ncol, 10, 32, 32).transpose(0, 2, 1, 3).reshape(32 * ncol, 320)
    grid_g = samples[:ncol * 10].reshape(ncol, 10, 32, 32).transpose(0, 2, 1, 3).reshape(32 * ncol, 320)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(grid_r, cmap="gray", vmin=0, vmax=1); axes[0].set_title("DIV2K 训练图（100 张风景）"); axes[0].axis("off")
    axes[1].imshow(grid_g, cmap="gray", vmin=0, vmax=1); axes[1].set_title(f"{args.scheme} 生成样本"); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"summary_div2k_{args.scheme}.png"), dpi=140); plt.close(fig)
    print("saved runs/summary_", args.tag, "_", args.scheme, ".png")

if __name__ == "__main__":
    main()
