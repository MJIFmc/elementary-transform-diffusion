"""K 边界图：读取 metrics_kn_{data}_K*.json，画 (K, 指标) 曲线。"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def load():
    out = {}
    for f in glob.glob(os.path.join(ROOT, "runs", "metrics_kn_*.json")):
        d = json.load(open(f))
        out.setdefault(d["data"], []).append(d)
    for k in out:
        out[k].sort(key=lambda x: x["K"])
    return out

def main():
    data = load()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    metrics = [
        ("ce_over_lnK", "CE / ln K（条件锐度，越低越尖）", True),
        ("class_entropy_norm", "类别熵 / ln10", False),
        ("conf", "分类器置信度", False),
        ("gen_density", "生成密度（除以 K-1）", False),
        ("eff_rank", "生成有效秩", False),
        ("memorization_ratio", "记忆比（测试 NN / 生成 NN）", False),
    ]
    colors = {"mnist": "#2b7bba", "cifar": "#d62728"}
    for ax, (key, title, logx) in zip(axes.flat, metrics):
        for name, rows in data.items():
            ks = [r["K"] for r in rows]
            vs = [r[key] for r in rows]
            ax.plot(ks, vs, "o-", color=colors.get(name, "gray"), label=name)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("K（灰度级数）")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if key == "gen_density":
            for name, rows in data.items():
                ax.axhline(np.mean([r["real_density"] for r in rows]), ls="--", lw=1,
                           color=colors.get(name, "gray"), alpha=0.6)
        ax.legend(fontsize=8)
    fig.suptitle("K 值扫描：MNIST（28×28）vs CIFAR-10 灰度（32×32），行吸收 + K 类采样，各 8k 步", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(ROOT, "runs", "fig_k_boundary.png"), dpi=140)
    print("saved runs/fig_k_boundary.png")

if __name__ == "__main__":
    main()
