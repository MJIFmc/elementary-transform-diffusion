"""CIFAR-10 灰度 32×32 评估：分类器指标、像素统计、多样性、秩/有效秩、轨迹。"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_cifar import load_cifar10_gray, rank_stats
from model import SmallUNet
from processes import GrayRowAbsorbProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

class CifarClf(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),      # 16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),     # 8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # 4
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))
    def forward(self, x):
        return self.net(x)

def train_clf(Xtr, ytr, Xte, yte, dev, epochs=10, batch=256):
    a = torch.from_numpy(Xtr.astype(np.float32) / 255).unsqueeze(1)
    b = torch.from_numpy(ytr.astype(np.int64))
    c = torch.from_numpy(Xte.astype(np.float32) / 255).unsqueeze(1)
    model = CifarClf().to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(a)); correct = total = 0
        for s in range(0, len(a), batch):
            ix = perm[s:s + batch]; xb = a[ix].to(dev); yb = b[ix].to(dev)
            logits = model(xb); loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (logits.argmax(1) == yb).sum().item(); total += len(ix)
        print(f"clf ep{ep+1} train-acc={correct/total:.4f}", flush=True)
    model.eval(); correct = 0
    with torch.no_grad():
        for s in range(0, len(c), batch):
            pred = model(c[s:s + batch].to(dev)).argmax(1).cpu()
            correct += (pred == torch.from_numpy(yte.astype(np.int64))[s:s + batch]).sum().item()
    acc = correct / len(c); print(f"CIFAR 灰度 CNN 测试准确率={acc:.4f}", flush=True)
    return model, acc

@torch.no_grad()
def score(model, x, dev, batch=500):
    logits = torch.cat([model(x[s:s + batch].to(dev)).cpu() for s in range(0, len(x), batch)])
    p = logits.softmax(1); conf, lab = p.max(1)
    return lab.numpy(), conf.numpy()

def pair_mse(x, n_pair=6000, seed=8):
    rng = np.random.default_rng(seed); n = len(x)
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair); keep = i != j
    d = ((x[i[keep]] - x[j[keep]]) ** 2).reshape(keep.sum(), -1).mean(1)
    return float(d.mean()), float(d.std())

def effective_rank(imgs, sample=500, seed=3):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), min(sample, len(imgs)), replace=False)
    eff = []
    for i in idx:
        sv = np.linalg.svd(imgs[i], compute_uv=False)
        p = sv / (sv.sum() + 1e-12); p = p[p > 1e-12]
        eff.append(float(np.exp(-(p * np.log(p)).sum())))
    return float(np.mean(eff)), float(np.std(eff))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261211); ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--scheme", default="grayA", choices=["grayA", "grayA256"])
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    tar = "$DATA_DIR/cifar-10-python.tar.gz"
    tr_x, tr_y, te_x, te_y = load_cifar10_gray(tar, os.path.join(ROOT, "data", "cifar10_gray32.npz"), size=args.H)
    tr_f = tr_x.astype(np.float32) / 255; te_f = te_x.astype(np.float32) / 255

    print("== train CIFAR-gray classifier ==", flush=True)
    clf, clf_acc = train_clf(tr_x, tr_y, te_x, te_y, dev, epochs=10)

    ck = torch.load(os.path.join(ROOT, "ckpt", f"cifar_{args.scheme}.pt"), map_location=dev)
    from processes import build_process
    proc = build_process(args.scheme, dev, H=args.H)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1); t0 = time.time()
    samples = proc.sample(model, args.n_gen).cpu().numpy()[:, 0]
    sec = time.time() - t0

    rl = torch.from_numpy(samples[:, None])
    lab, conf = score(clf, rl, dev)
    p = np.bincount(lab, minlength=10) / len(lab)
    ent = -np.sum(p[p > 0] * np.log(p[p > 0]))
    div_m, div_s = pair_mse(samples)
    real_div_m, real_div_s = pair_mse(tr_f, seed=9)
    eff_m, eff_s = effective_rank(samples)
    eff_rm, eff_rs = effective_rank(tr_f)
    rstats_real = rank_stats(tr_f, sample=400); rstats_gen = rank_stats(samples, sample=400)
    traj = proc.sample(model, 1, return_trajectory=True)[1]

    result = {
        "clf_test_acc": clf_acc, "real_gray_mean": float(tr_f.mean()), "gen_gray_mean": float(samples.mean()),
        "real_gray_std": float(tr_f.std()), "gen_gray_std": float(samples.std()),
        "real_class_entropy_norm": 1.0, "gen_class_entropy_norm": float(ent / np.log(10)),
        "gen_class_counts": np.bincount(lab, minlength=10).tolist(), "gen_conf": float(conf.mean()),
        "real_conf_trainset_est": None,
        "real_pairwise_gray_mse": real_div_m, "gen_pairwise_gray_mse": div_m,
        "gen_pairwise_gray_mse_std": div_s,
        "real_effective_rank": {"mean": eff_rm, "std": eff_rs},
        "gen_effective_rank": {"mean": eff_m, "std": eff_s},
        "real_rank_by_tolerance": rstats_real, "gen_rank_by_tolerance": rstats_gen,
        "sample_seconds": sec,
    }
    json.dump(result, open(os.path.join(ROOT, "runs", f"metrics_cifar_{args.scheme}.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("by_tolerance")}, ensure_ascii=False, indent=1))

    # 可视化
    grid_r = tr_f[:100].reshape(10, 10, args.H, args.H).transpose(0, 2, 1, 3).reshape(10 * args.H, 10 * args.H)
    grid_g = samples[:100].reshape(10, 10, args.H, args.H).transpose(0, 2, 1, 3).reshape(10 * args.H, 10 * args.H)
    var_map = samples.var(0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(grid_r, cmap="gray", vmin=0, vmax=1); axes[0, 0].set_title("真实 CIFAR-10 灰度 32×32"); axes[0, 0].axis("off")
    axes[0, 1].imshow(grid_g, cmap="gray", vmin=0, vmax=1); axes[0, 1].set_title("grayA@CIFAR 生成样本"); axes[0, 1].axis("off")
    axes[1, 0].hist(tr_f.ravel(), bins=50, density=True, alpha=0.55, label="真实")
    axes[1, 0].hist(samples.ravel(), bins=50, density=True, alpha=0.55, label="生成"); axes[1, 0].set_title("像素灰度分布"); axes[1, 0].legend()
    im = axes[1, 1].imshow(var_map, cmap="viridis"); axes[1, 1].set_title("生成逐像素方差")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"summary_cifar_{args.scheme}.png"), dpi=140); plt.close(fig)

    # 轨迹条
    strip = np.concatenate([1 - arr for _, arr in traj], axis=1)
    fig2, ax = plt.subplots(figsize=(12, 3))
    ax.imshow(strip, cmap="gray", vmin=0, vmax=1)
    ax.set_title("grayA@CIFAR 单样本生成过程：" + " → ".join(lb for lb, _ in traj), fontsize=8)
    ax.axis("off"); fig.tight_layout()
    fig2.savefig(os.path.join(ROOT, "runs", f"traj_cifar_{args.scheme}.png"), dpi=140); plt.close(fig2)
    print(f"saved runs/summary_cifar_{args.scheme}.png", flush=True)

if __name__ == "__main__":
    main()
