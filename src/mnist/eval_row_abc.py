"""第二批实验评估：S5 rowA / rowB / rowC 指标、秩相关性、轨迹对比与总汇总图。"""
import json, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_mnist, binarize, balanced_idx
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device
from evaluate import Clf, train_classifier, clf_scores, diversity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=1200)
    ap.add_argument("--seed_data", type=int, default=20261207)
    ap.add_argument("--n_gen", type=int, default=1000)
    ap.add_argument("--schemes", default="rowA,rowB,rowC")
    ap.add_argument("--out", default="metrics.json")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    dev = get_device()
    Xtr, ytr, Xte, yte = load_mnist(os.path.join(ROOT, "data"))
    idx = balanced_idx(ytr, args.per_class, args.seed_data)
    x_tr_bin = binarize(Xtr[idx])
    train_ranks = np.array([int(np.linalg.matrix_rank(a)) for a in x_tr_bin])

    print("== 训练评估分类器 ==", flush=True)
    clf, clf_acc = train_classifier(Xtr, ytr, Xte, yte, dev)

    metrics_path = os.path.join(ROOT, "runs", args.out)
    results = json.load(open(metrics_path, encoding="utf-8")) if os.path.exists(metrics_path) else {}
    results.setdefault("reference", {})["real_rank_mean"] = float(train_ranks.mean())
    results["reference"]["real_rank_std"] = float(train_ranks.std())
    results["reference"]["real_low_rank_rate"] = float((train_ranks <= 1).mean())

    schemes = args.schemes.split(",")
    labels = {"rowA": "S5-A 全黑吸收(无条件)", "rowB": "S5-B 对角画布(随机序)", "rowC": "S5-C 阶梯→固定序",
              "mask": "S2 逐像素掩码扩散", "gauss": "S1 高斯扩散"}
    n_gen = args.n_gen
    all_gen_ranks = {}
    trajs = {}

    for scheme in schemes:
        ck = os.path.join(ROOT, "ckpt", f"{scheme}.pt")
        if not os.path.exists(ck):
            print(f"== [{scheme}] 无 ckpt，跳过 =="); continue
        print(f"== [{scheme}] 生成 {args.n_gen} 张 ==", flush=True)
        set_seed(args.seed_data + hash(scheme) % 10000)
        proc = build_process(scheme, dev, train_ranks=train_ranks if scheme != "mask" else None)
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev)["ema"])
        t0 = time.time()
        if scheme in ("rowA", "mask"):
            samples = proc.sample(model, args.n_gen).cpu().numpy()
            req_r = None
        else:
            samples_t, req_r_t = proc.sample(model, args.n_gen, return_r=True)
            samples = samples_t.cpu().numpy()
            req_r = req_r_t.cpu().numpy()
        dt = time.time() - t0

        lab, conf = clf_scores(clf, torch.from_numpy(samples), dev)
        pc = np.bincount(lab, minlength=10) / len(lab)
        ent = -np.sum(pc[pc > 0] * np.log(pc[pc > 0]))
        div_m, div_s = diversity(samples)
        gen_ranks = np.array([int(np.linalg.matrix_rank(a[0])) for a in samples])
        all_gen_ranks[scheme] = gen_ranks
        zero_rows = np.array([int((a[0].sum(1) == 0).sum()) for a in samples])
        var_map = samples.reshape(args.n_gen, -1).var(0).reshape(28, 28)

        # 单图 10x10 + 方差
        grid = samples[:100].reshape(10, 10, 28, 28).transpose(0, 2, 1, 3).reshape(280, 280)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        axes[0].imshow(1 - grid, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"{labels[scheme]} 生成 10×10"); axes[0].axis("off")
        im = axes[1].imshow(var_map, cmap="viridis")
        axes[1].set_title("逐像素方差"); axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "runs", f"gen_{args.tag}{scheme}.png"), dpi=130)
        plt.close(fig)

        # 采样轨迹可视化
        trajs[scheme] = proc.sample_trajectory(model, r=13) if hasattr(proc, "sample_trajectory") else []

        rec = {
            "class_entropy": float(ent),
            "class_entropy_norm": float(ent / np.log(10)),
            "mean_conf": float(conf.mean()),
            "class_counts": np.bincount(lab, minlength=10).tolist(),
            "pixel_density": float(samples.mean()),
            "diversity_hamming_mean": div_m,
            "diversity_hamming_std": div_s,
            "gen_rank_mean": float(gen_ranks.mean()),
            "gen_rank_std": float(gen_ranks.std()),
            "low_rank_rate_le1": float((gen_ranks <= 1).mean()),
            "zero_rows_mean": float(zero_rows.mean()),
            "sample_seconds": dt,
        }
        if req_r is not None:
            def _rankdata(a):
                order = np.argsort(a, kind="mergesort")
                ranks = np.empty_like(order, dtype=np.float64)
                sa = a[order]
                i = 0
                while i < len(sa):
                    j = i + 1
                    while j < len(sa) and sa[j] == sa[i]:
                        j += 1
                    r_val = 0.5 * (i + j - 1) + 1.0
                    ranks[order[i:j]] = r_val
                    i = j
                return ranks
            rx, ry = _rankdata(req_r), _rankdata(gen_ranks)
            rho = float(np.corrcoef(rx, ry)[0, 1])
            n_obs = len(req_r)
            t_stat = rho * np.sqrt((n_obs - 2) / max(1e-12, 1 - rho * rho))
            # 正态近似双尾 p 值（n=1000 时极准）
            import math
            pval = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
            pearson = float(np.corrcoef(req_r, gen_ranks)[0, 1])
            rec["rank_spearman"] = float(rho)
            rec["rank_spearman_p"] = float(pval)
            rec["rank_pearson"] = pearson
            rec["req_vs_gen_mae"] = float(np.abs(req_r - gen_ranks).mean())
            # 分 r 统计均值
            by_r = {}
            for rv in sorted(set(req_r.tolist())):
                m_ = req_r == rv
                if m_.sum() >= 5:
                    by_r[int(rv)] = [int(m_.sum()), float(gen_ranks[m_].mean()), float(gen_ranks[m_].std())]
            rec["by_req_rank"] = by_r
        results[scheme] = rec
        print(f"  熵={rec['class_entropy_norm']:.3f} 置信={rec['mean_conf']:.3f} 像素率={rec['pixel_density']:.3f} "
              f"Hamm={div_m:.3f} 秩={rec['gen_rank_mean']:.2f}±{rec['gen_rank_std']:.2f} "
              f"低秩率={rec['low_rank_rate_le1']:.3f}" +
              (f" | Spearman={rec['rank_spearman']:.3f}(p={rec['rank_spearman_p']:.1e})" if req_r is not None else ""),
              flush=True)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- 画 S5 总对比图：样本网格 + 指标 + 秩分布 + 请求秩vs实现秩 ----
    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 0.9, 0.9], hspace=0.38, wspace=0.28)
    for c, scheme in enumerate(schemes):
        if scheme not in results: continue
        ck = torch.load(os.path.join(ROOT, "ckpt", f"{scheme}.pt"), map_location=dev)
        proc = build_process(scheme, dev, train_ranks=train_ranks)
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        model.load_state_dict(ck["ema"])
        set_seed(20261209 + c)
        s = proc.sample(model, 64).cpu().numpy()
        grid = s.reshape(8, 8, 28, 28).transpose(0, 2, 1, 3).reshape(224, 224)
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(1 - grid, cmap="gray", vmin=0, vmax=1)
        m = results[scheme]
        ax.set_title(f"{labels[scheme]}\n熵={m['class_entropy_norm']:.2f} 置信={m['mean_conf']:.2f} "
                     f"多样性={m['diversity_hamming_mean']:.3f}\n平均秩={m['gen_rank_mean']:.1f} 低秩率={m['low_rank_rate_le1']:.3f}",
                     fontsize=9)
        ax.axis("off")

    # 第二行：终点秩直方图、请求秩 vs 实现秩、指标柱状图
    ax_h = fig.add_subplot(gs[1, 0])
    bins = np.arange(-0.5, 29.5, 1)
    ax_h.hist(train_ranks, bins=bins, density=True, histtype="step", lw=1.8, color="k", label="真实数据")
    cols = {"rowA": "#2b7bba", "rowB": "#2ca02c", "rowC": "#ff7f0e", "mask": "#9467bd", "gauss": "#8c564b"}
    for s in schemes:
        if s in all_gen_ranks:
            ax_h.hist(all_gen_ranks[s], bins=bins, density=True, alpha=0.4, color=cols[s], label=s)
    ax_h.set_xlabel("图像矩阵秩"); ax_h.set_ylabel("密度"); ax_h.set_title("生成终点秩分布 vs 真实数据", fontsize=9.5)
    ax_h.legend(fontsize=7.5)

    ax_r = fig.add_subplot(gs[1, 1])
    for s in ("rowB", "rowC"):
        if s in results and "by_req_rank" in results[s]:
            ks = sorted(results[s]["by_req_rank"].keys())
            ys = [results[s]["by_req_rank"][k][1] for k in ks]
            es = [results[s]["by_req_rank"][k][2] for k in ks]
            ax_r.errorbar(ks, ys, yerr=es, fmt="o-", capsize=2, label=f"{s} (ρ={results[s]['rank_spearman']:.3f})", color=cols[s])
    ax_r.plot([5, 20], [5, 20], "k--", lw=1, label="y=x (精确控制)")
    ax_r.set_xlabel("输入请求的秩 r"); ax_r.set_ylabel("生成图像的实测秩"); ax_r.set_title("条件秩可控性 (S5-B / S5-C)", fontsize=9.5)
    ax_r.legend(fontsize=7.5)

    ax_b = fig.add_subplot(gs[1, 2])
    cmp_keys = [k for k in ["gauss", "mask", "elem", "rowA", "rowB", "rowC"] if k in results]
    cmp_names = [{"gauss":"S1 gauss","mask":"S2 mask","elem":"S3a elem","rowA":"S5-A","rowB":"S5-B","rowC":"S5-C"}[k] for k in cmp_keys]
    x_pos = np.arange(len(cmp_keys))
    w_ = 0.35
    ax_b.bar(x_pos - w_/2, [results[k]["class_entropy_norm"] for k in cmp_keys], w_, label="熵/ln10", color="#2b7bba")
    ax_b.bar(x_pos + w_/2, [results[k]["diversity_hamming_mean"] * 5 for k in cmp_keys], w_, label="多样性×5", color="#2ca02c")
    ax_b.set_xticks(x_pos); ax_b.set_xticklabels(cmp_names, rotation=20, fontsize=8)
    ax_b.set_title("与前批方案总对比", fontsize=9.5); ax_b.legend(fontsize=7.5)

    # 第三行：S5-A/B/C 生成轨迹对比（取统一最多 8 帧展示）
    for c, s in enumerate(schemes):
        if s not in trajs or not trajs[s]: continue
        tr = trajs[s]
        # 把最多 7 帧拼成一条横条
        strip = np.concatenate([1 - arr for _, arr in tr], axis=1)
        ax_t = fig.add_subplot(gs[2, c])
        ax_t.imshow(strip, cmap="gray", vmin=0, vmax=1)
        ax_t.set_title(f"{s} 单样本生成过程：" + " → ".join(lb for lb, _ in tr), fontsize=7.5)
        ax_t.axis("off")

    fig.suptitle("第二批实验：允许乘零的行吸收扩散 S5-A / S5-B / S5-C（MNIST 28×28，各 12k 步）", fontsize=12)
    fig.savefig(os.path.join(ROOT, "runs", f"summary_{args.tag}rowABC.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved runs/summary_{args.tag}rowABC.png")

if __name__ == "__main__":
    main()
