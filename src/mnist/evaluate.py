"""评估：训练分类器 → 每方案生成 1000 张 → 预注册指标 + 网格图 + 汇总表。
预注册预期（写于训练前，参数表.md §5）：
  gauss / mask ≈ 正常数字；elem 无结构或塌缩；elem_small 输出趋均值图或记忆。
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import load_mnist, binarize
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device

class Clf(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
    def forward(self, x):
        return self.net(x)

def train_classifier(Xtr, ytr, Xte, yte, dev, epochs=3, batch=256):
    Xtr = torch.from_numpy(binarize(Xtr)).unsqueeze(1)
    ytr_t = torch.from_numpy(ytr.astype(np.int64))
    Xte_t = torch.from_numpy(binarize(Xte)).unsqueeze(1)
    clf = Clf().to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    n = Xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, correct, lsum = 0, 0, 0.0
        for s in range(0, n, batch):
            ix = perm[s:s + batch]
            xb, yb = Xtr[ix].to(dev), ytr_t[ix].to(dev)
            logits = clf(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            lsum += loss.item() * len(ix)
            tot += len(ix); correct += (logits.argmax(1) == yb).sum().item()
        print(f"  clf epoch {ep+1}: loss {lsum/tot:.4f} train-acc {correct/tot:.4f}", flush=True)
    clf.eval()
    correct = 0
    with torch.no_grad():
        for s in range(0, len(Xte_t), batch):
            xb = Xte_t[s:s + batch].to(dev)
            pred = clf(xb).argmax(1).cpu()
            correct += (pred == torch.from_numpy(yte[s:s + batch].astype(np.int64))).sum().item()
    acc = correct / len(Xte_t)
    print(f"  clf 测试集 acc = {acc:.4f}（要求 ≥0.98）", flush=True)
    return clf, acc

@torch.no_grad()
def clf_scores(clf, samples, dev, batch=500):
    logits = []
    for s in range(0, samples.shape[0], batch):
        logits.append(clf(samples[s:s + batch].to(dev)).cpu())
    logits = torch.cat(logits)
    probs = torch.softmax(logits, dim=1)
    conf, labels = probs.max(1)
    return labels.numpy(), conf.numpy()

def diversity(samples, n_pair=400, seed=7):
    rng = np.random.default_rng(seed)
    n = samples.shape[0]
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair)
    keep = i != j
    d = (samples[i[keep]].reshape(len(i[keep]), -1) != samples[j[keep]].reshape(len(j[keep]), -1)).mean(1)
    return float(d.mean()), float(d.std())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    dev = get_device()
    schemes = ["gauss", "mask", "elem", "elem_small"]
    Xtr, ytr, Xte, yte = load_mnist(os.path.join(args.root, "data"))
    print("== 训练评估分类器 ==", flush=True)
    clf, clf_acc = train_classifier(Xtr, ytr, Xte, yte, dev)
    # 真实数据基准
    Xte_b = torch.from_numpy(binarize(Xte[:2000])).unsqueeze(1)
    lab_r, conf_r = clf_scores(clf, Xte_b, dev)
    ref = {
        "clf_test_acc": clf_acc,
        "real_conf": float(conf_r.mean()),
        "real_pixel_density": float(binarize(Xte).mean()),
        "real_class_counts": np.bincount(lab_r, minlength=10).tolist(),
    }
    results = {"reference": ref}
    os.makedirs(os.path.join(args.root, "runs"), exist_ok=True)
    for scheme in schemes:
        ck = os.path.join(args.root, "ckpt", f"{scheme}.pt")
        if not os.path.exists(ck):
            print(f"== [{scheme}] 无 ckpt，跳过 =="); continue
        print(f"== [{scheme}] 生成 {args.n_gen} 张 ==", flush=True)
        set_seed(args.seed + hash(scheme) % 10000)
        proc = build_process(scheme, dev)
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev)["ema"])
        t0 = time.time()
        samples = proc.sample(model, args.n_gen).cpu().numpy()   # (n,1,28,28) ∈{0,1}
        dt = time.time() - t0
        lab, conf = clf_scores(clf, torch.from_numpy(samples), dev)
        ent = -np.sum((pc := np.bincount(lab, minlength=10) / len(lab))[pc > 0] * np.log(pc[pc > 0]))
        div_m, div_s = diversity(samples)
        var_map = samples.reshape(args.n_gen, -1).var(0).reshape(28, 28)
        # 10×10 网格
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grid = samples[:100].reshape(10, 10, 28, 28).transpose(0, 2, 1, 3).reshape(280, 280)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        axes[0].imshow(1 - grid, cmap="gray", vmin=0, vmax=1); axes[0].set_title(f"{scheme} 生成 10×10"); axes[0].axis("off")
        im = axes[1].imshow(var_map, cmap="viridis"); axes[1].set_title("逐像素方差（塌缩→黑）"); axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        fig.tight_layout()
        fig.savefig(os.path.join(args.root, "runs", f"gen_{scheme}.png"), dpi=130)
        plt.close(fig)
        results[scheme] = {
            "class_entropy": float(ent), "class_entropy_norm": float(ent / np.log(10)),
            "mean_conf": float(conf.mean()),
            "class_counts": np.bincount(lab, minlength=10).tolist(),
            "pixel_density": float(samples.mean()),
            "diversity_hamming_mean": div_m, "diversity_hamming_std": div_s,
            "sample_seconds": dt,
        }
        print(f"  熵(归一) {ent/np.log(10):.3f} | 置信 {conf.mean():.3f} | 像素率 {samples.mean():.3f} | "
              f"Hamm {div_m:.3f}±{div_s:.3f} | {dt:.0f}s", flush=True)
    with open(os.path.join(args.root, "runs", "metrics.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
