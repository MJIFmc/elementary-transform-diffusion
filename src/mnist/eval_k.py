"""K 级扫描评估：分类器（缓存）+ 指标 + 边界图。

用法：python eval_k.py --data mnist --K 16 --n_gen 500
汇总时读取 runs/metrics_kn_*.json 画图（见 make_k_figure.py）。
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x): return self.net(x)

def get_clf(data, dev):
    """返回在原始（256 级）数据上训练的缓存分类器。"""
    path = os.path.join(ROOT, "ckpt", f"clf_{data}.pt")
    if data == "cifar":
        from evaluate_cifar_gray import CifarClf
        clf = CifarClf().to(dev)
    else:
        clf = Clf().to(dev)
    if os.path.exists(path):
        clf.load_state_dict(torch.load(path, map_location=dev)); clf.eval(); return clf
    if data == "mnist":
        import gzip
        def parse(p):
            with gzip.open(p, "rb") as f: d = f.read()
            nd = d[3]; dims = [int.from_bytes(d[4+4*i:8+4*i], "big") for i in range(nd)]
            return np.frombuffer(d, np.uint8, offset=4+4*nd).reshape(dims)
        X = parse(os.path.join(ROOT, "data", "train-images-idx3-ubyte.gz"))
        y = parse(os.path.join(ROOT, "data", "train-labels-idx1-ubyte.gz"))
        Xt = torch.from_numpy(X[:20000].astype(np.float32) / 255).unsqueeze(1)
        yt = torch.from_numpy(y[:20000].astype(np.int64))
    else:
        d = np.load(os.path.join(ROOT, "data", "cifar10_gray32.npz"))
        Xt = torch.from_numpy(d["train_x"][:20000].astype(np.float32) / 255).unsqueeze(1)
        yt = torch.from_numpy(d["train_y"][:20000].astype(np.int64))
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for ep in range(6):
        perm = torch.randperm(len(Xt)); tot = 0
        for s in range(0, len(Xt), 256):
            ix = perm[s:s+256]; xb = Xt[ix].to(dev); yb = yt[ix].to(dev)
            loss = F.cross_entropy(clf(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval(); torch.save(clf.state_dict(), path)
    return clf

@torch.no_grad()
def score(clf, x, dev):
    logits = torch.cat([clf(x[s:s+500].to(dev)).cpu() for s in range(0, len(x), 500)])
    p = logits.softmax(1); conf, lab = p.max(1)
    return lab.numpy(), conf.numpy()

def eff_rank(imgs, sample=200, seed=3):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), min(sample, len(imgs)), replace=False)
    out = []
    for i in idx:
        sv = np.linalg.svd(imgs[i], compute_uv=False)
        p = sv / (sv.sum() + 1e-12); p = p[p > 1e-12]
        out.append(float(np.exp(-(p * np.log(p)).sum())))
    return float(np.mean(out))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(ROOT, "data", "k", f"{args.data}_K{args.K}.npz"))
    tr = d["train_x"].astype(np.float32); va = d["val_x"].astype(np.float32)
    ytr = d["train_y"]
    K, H = args.K, d["train_x"].shape[1]
    ck = torch.load(os.path.join(ROOT, "ckpt", f"kn_{args.data}_K{K}.pt"), map_location=dev)
    proc = LevelCategoricalProcess(device=dev, H=H, K=K)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1)
    s = proc.sample(model, args.n_gen).cpu().numpy()[:, 0]

    clf = get_clf(args.data, dev)
    lab, conf = score(clf, torch.from_numpy(s[:, None]), dev)
    p = np.bincount(lab, minlength=10) / len(lab)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    # 多样性：样本对差异像素比例
    rng = np.random.default_rng(7); n = len(s)
    i = rng.integers(0, n, 3000); j = rng.integers(0, n, 3000); keep = i != j
    div = float((np.abs(s[i[keep]] - s[j[keep]]).reshape(len(i[keep]), -1) > 0).mean())
    # NN 记忆比（L1）
    T = tr.reshape(len(tr), -1)
    dg = np.array([np.abs(T - x.reshape(1, -1)).mean(1).min() for x in s[:200]])
    dv = np.array([np.abs(T - x.reshape(1, -1)).mean(1).min() for x in va[:200]])
    loss = np.loadtxt(os.path.join(ROOT, "runs", f"loss_kn_{args.data}_K{K}.csv"))
    r = {
        "data": args.data, "K": K, "H": H,
        "gen_density": float(s.mean() / (K - 1)), "real_density": float(tr.mean() / (K - 1)),
        "class_entropy_norm": float(ent / np.log(10)), "conf": float(conf.mean()),
        "pair_diff": div, "eff_rank": float(eff_rank(s / (K - 1))),
        "real_eff_rank": float(eff_rank(tr / (K - 1))),
        "memorization_ratio": float(dv.mean() / (dg.mean() + 1e-9)),
        "train_ce": float(loss[-1000:].mean()),
        "ce_over_lnK": float(loss[-1000:].mean() / np.log(K)),
        "sample_seconds": None,
    }
    print(json.dumps(r, ensure_ascii=False))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_kn_{args.data}_K{K}.json"), "w"), ensure_ascii=False, indent=2)

    ncol = min(10, len(s) // 10)
    g = (s[:ncol*10] / (K - 1)).reshape(ncol, 10, H, H).transpose(0, 2, 1, 3).reshape(H*ncol, H*10)
    gtr = (tr[:ncol*10] / (K - 1)).reshape(ncol, 10, H, H).transpose(0, 2, 1, 3).reshape(H*ncol, H*10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(1 - gtr, cmap="gray", vmin=0, vmax=1); axes[0].set_title(f"{args.data} K={K} 训练"); axes[0].axis("off")
    axes[1].imshow(1 - g, cmap="gray", vmin=0, vmax=1); axes[1].set_title(f"{args.data} K={K} 生成"); axes[1].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"summary_kn_{args.data}_K{K}.png"), dpi=130); plt.close(fig)
    print("saved runs/summary_kn_", args.data, "_K", K, ".png")

if __name__ == "__main__":
    main()
