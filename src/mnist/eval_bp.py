"""位平面堆叠评估：分平面生成 → 堆叠 → 与真实图像/直接 K 类模型对比。

用法：python eval_bp.py --n_gen 500
产物：runs/metrics_bp.json、runs/fig_bp_stack.png、runs/fig_bp_planes.png
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import SmallUNet
from processes import RowAbsorbProcess, LevelCategoricalProcess
from common import set_seed, get_device
from eval_k import get_clf, score, eff_rank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
H = 32

def tag_of(kind, p, data):
    return f"{kind}_p{p}" if data == "cifar" else f"{data}_{kind}_p{p}"

def load_plane(kind, p, dev, data="cifar"):
    path = os.path.join(ROOT, "ckpt", f"bp_{tag_of(kind, p, data)}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location=dev)
    proc = (RowAbsorbProcess("rowA", device=dev, H=H) if kind == "bin"
            else LevelCategoricalProcess(device=dev, H=H, K=3 if kind == "tern" else 4))
    m = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    m.load_state_dict(ck["ema"]); m.eval()
    return proc, m

def plane_ce(kind, p, data="cifar"):
    f = os.path.join(ROOT, "runs", f"loss_bp_{tag_of(kind, p, data)}.csv")
    return float(np.loadtxt(f)[-1000:].mean()) if os.path.exists(f) else None

def pair_stats(x, seed=7, n_pair=3000):
    rng = np.random.default_rng(seed); n = len(x)
    i = rng.integers(0, n, n_pair); j = rng.integers(0, n, n_pair); keep = i != j
    d = np.abs(x[i[keep]] - x[j[keep]]).reshape(int(keep.sum()), -1)
    return float((d > 0).mean()), float((d ** 2).mean())

def nn_dist(q, ref, n=200):
    R = ref.reshape(len(ref), -1)
    return np.array([np.abs(R - x.reshape(1, -1)).mean(1).min() for x in q[:n]])

def plane_agreement(planes):
    out = [float((planes[a] == planes[b]).mean())
           for a in range(len(planes)) for b in range(a + 1, len(planes))]
    return float(np.mean(out)) if out else None

def metrics(name, gen_lv, scale, real_lv, val_lv, clf, dev,
            planes_gen=None, planes_real=None):
    g = gen_lv.astype(np.float32) / scale
    r = real_lv.astype(np.float32) / scale
    va = val_lv.astype(np.float32) / scale
    lab, conf = score(clf, torch.from_numpy(g[:, None]), dev)
    p = np.bincount(lab, minlength=10) / len(lab)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    gd, gm = pair_stats(g); rd, rm = pair_stats(r)
    dg = nn_dist(g, r); dv = nn_dist(va, r)
    out = {
        "name": name, "levels": int(scale) + 1,
        "gen_density": float(g.mean()), "real_density": float(r.mean()),
        "pair_diff": gd, "real_pair_diff": rd,
        "pair_mse": gm, "real_pair_mse": rm,
        "class_entropy_norm": float(ent / np.log(10)), "conf": float(conf.mean()),
        "eff_rank": eff_rank(g), "real_eff_rank": eff_rank(r),
        "memorization_ratio": float(dv.mean() / (dg.mean() + 1e-9)),
    }
    if planes_gen is not None:
        out["plane_agreement"] = plane_agreement(planes_gen)
        out["real_plane_agreement"] = plane_agreement(planes_real)
    return out

def plane_stats(real, gen):
    """逐平面：密度、水平 1 阶自相关、相邻像素一致率（量化空间平滑度）。"""
    def ac(x):
        a = x[:, :, :-1].astype(np.float32); b = x[:, :, 1:].astype(np.float32)
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-9))
    def agree(x):
        return float((x[:, :, :-1] == x[:, :, 1:]).mean())
    out = {}
    for p in sorted(gen):
        r, g = real[p], gen[p]
        lv = int(max(r.max(), g.max())) + 1
        out[f"p{p}"] = {"real_density": float(r.mean()), "gen_density": float(g.mean()),
                        "real_hist": (np.bincount(r.ravel(), minlength=lv) / r.size).tolist(),
                        "gen_hist": (np.bincount(g.ravel(), minlength=lv) / g.size).tolist(),
                        "real_autocorr": ac(r), "gen_autocorr": ac(g),
                        "real_neighbor_agree": agree(r), "gen_neighbor_agree": agree(g)}
    return out

def row(imgs, scale, ncol=10):
    n = min(ncol, len(imgs))
    return np.concatenate([imgs[i].astype(np.float32) / scale for i in range(n)], axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--data", default="cifar", choices=["cifar", "mnist"])
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    data = args.data
    global H
    H = 32 if data == "cifar" else 28
    sfx = "" if data == "cifar" else f"_{data}"
    NAME = "CIFAR" if data == "cifar" else "MNIST"
    ref = np.load(os.path.join(ROOT, "data", "bp", f"{data}_ref.npz"))
    tr8, va8 = ref["train8"], ref["val8"]
    tr16, va16 = ref["train_x"], ref["val_x"]
    tr81, va81 = ref["train81"], ref["val81"]
    clf = get_clf(data, dev)

    B, T, ce = {}, {}, {}
    set_seed(args.seed + 1)
    for p in range(8):
        lm = load_plane("bin", p, dev, data)
        if lm is None:
            continue
        proc, m = lm
        B[p] = proc.sample(m, args.n_gen).cpu().numpy()[:, 0].astype(np.int32)
        ce[f"bin_p{p}"] = plane_ce("bin", p, data)
    for p in range(4):
        lm = load_plane("tern", p, dev, data)
        if lm is None:
            continue
        proc, m = lm
        T[p] = proc.sample(m, args.n_gen).cpu().numpy()[:, 0].astype(np.int32)
        ce[f"tern_p{p}"] = plane_ce("tern", p, data)

    realB = {k: ((tr8 >> k) & 1).astype(np.int32) for k in range(8)}
    realT = {k: ((tr81 // (3 ** k)) % 3).astype(np.int32) for k in range(4)}
    rng = np.random.default_rng(11)
    res, rows = [], []

    # ---- BP4：MSB 4 平面 → 16 级 ----
    if all(k in B for k in range(4, 8)):
        gen16 = sum(B[4 + k] << k for k in range(4))
        res.append(metrics("BP4 堆叠（MSB 4 平面，16 级）", gen16, 15, tr16, va16, clf, dev,
                           [B[4 + k] for k in range(4)], [realB[4 + k] for k in range(4)]))
        sh = {k: realB[4 + k][rng.permutation(len(tr8))] for k in range(4)}
        sh16 = sum(sh[k] << k for k in range(4))
        res.append(metrics("对照：真实平面跨图打乱", sh16, 15, tr16, va16, clf, dev,
                           [sh[k] for k in range(4)], [realB[4 + k] for k in range(4)]))
        rb = {k: (rng.random((args.n_gen, H, H)) < 0.5).astype(np.int32) for k in range(4)}
        rb16 = sum(rb[k] << k for k in range(4))
        res.append(metrics("对照：随机二值平面", rb16, 15, tr16, va16, clf, dev))
        rows += [(f"真实 {NAME} 灰度 16 级", row(tr16, 15)),
                 ("BP4：4 个 MSB 平面分别生成后堆叠", row(gen16, 15)),
                 ("对照：真实平面跨图打乱后堆叠", row(sh16, 15)),
                 ("对照：随机二值平面堆叠", row(rb16, 15))]

    # ---- T4：4 个三值平面 → 81 级 ----
    if all(k in T for k in range(4)):
        gen81 = sum(T[k] * (3 ** k) for k in range(4))
        res.append(metrics("T4 堆叠（4 个三值平面，81 级）", gen81, 80, tr81, va81, clf, dev,
                           [T[k] for k in range(4)], [realT[k] for k in range(4)]))
        sh = {k: realT[k][rng.permutation(len(tr8))] for k in range(4)}
        sh81 = sum(sh[k] * (3 ** k) for k in range(4))
        res.append(metrics("对照：真实三值平面跨图打乱", sh81, 80, tr81, va81, clf, dev))
        rows += [(f"真实 {NAME} 灰度 81 级", row(tr81, 80)),
                 ("T4：4 个三值平面分别生成后堆叠", row(gen81, 80)),
                 ("对照：真实三值平面跨图打乱", row(sh81, 80))]

    # ---- BP8：全部 8 平面 → 256 级 ----
    if all(k in B for k in range(8)):
        gen256 = sum(B[k] << k for k in range(8))
        res.append(metrics("BP8 堆叠（8 个二值平面，256 级）", gen256, 255, tr8, va8, clf, dev,
                           [B[k] for k in range(8)], [realB[k] for k in range(8)]))
        rows += [(f"真实 {NAME} 灰度 8-bit", row(tr8, 255)),
                 ("BP8：8 个二值平面分别生成后堆叠", row(gen256, 255))]

    # ---- 平面级图 ----
    prows = [(f"生成二值平面 p{p}（bit {p}）", row(B[p], 1)) for p in sorted(B)]
    prows += [(f"生成三值平面 p{p}", row(T[p], 2)) for p in sorted(T)]
    if prows:
        fig, axes = plt.subplots(len(prows), 1, figsize=(11, 1.25 * len(prows)))
        for ax, (title, arr) in zip(np.atleast_1d(axes), prows):
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1); ax.set_title(title, fontsize=8); ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"fig_bp_planes{sfx}.png"), dpi=130); plt.close(fig)

    if rows:
        fig, axes = plt.subplots(len(rows), 1, figsize=(11, 1.45 * len(rows)))
        for ax, (title, arr) in zip(np.atleast_1d(axes), rows):
            ax.imshow(arr, cmap="gray", vmin=0, vmax=1); ax.set_title(title, fontsize=9); ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, "runs", f"fig_bp_stack{sfx}.png"), dpi=130); plt.close(fig)

    pstats = {"bin": plane_stats(realB, B), "tern": plane_stats(realT, T)}
    out = {"n_gen": args.n_gen, "planes_ce": ce, "plane_stats": pstats, "variants": res}
    json.dump(out, open(os.path.join(ROOT, "runs", f"metrics_bp{sfx}.json"), "w"), ensure_ascii=False, indent=2)

    print("== 各平面训练 CE（归一化到 lnK）==")
    for k, v in ce.items():
        if v is not None:
            lnk = np.log(2) if k.startswith("bin") else np.log(3)
            print(f"  {k:10s} CE {v:.4f}  CE/lnK {v/lnk:.3f}")
    print("\n== 平面级统计（真实 vs 生成）==")
    print(f"{'平面':10s} {'真密度':>6s} {'生密度':>6s} {'真自相关':>8s} {'生自相关':>8s} {'真相邻一致':>10s} {'生相邻一致':>10s}")
    for kind in ("bin", "tern"):
        for k, v in pstats[kind].items():
            print(f"{kind+'_'+k:10s} {v['real_density']:6.3f} {v['gen_density']:6.3f} "
                  f"{v['real_autocorr']:8.3f} {v['gen_autocorr']:8.3f} "
                  f"{v['real_neighbor_agree']:10.3f} {v['gen_neighbor_agree']:10.3f}")
    print("\n== 堆叠结果 ==")
    print(f"{'方案':34s} {'级数':>4s} {'密度':>6s} {'真密度':>6s} {'差异率':>6s} {'真差异':>6s} "
          f"{'MSE':>7s} {'真MSE':>7s} {'熵':>6s} {'置信':>6s} {'秩':>6s} {'记忆比':>6s} {'平面一致':>8s}")
    for r in res:
        pa = r.get("plane_agreement")
        print(f"{r['name']:34s} {r['levels']:4d} {r['gen_density']:6.3f} {r['real_density']:6.3f} "
              f"{r['pair_diff']:6.3f} {r['real_pair_diff']:6.3f} {r['pair_mse']:7.4f} {r['real_pair_mse']:7.4f} "
              f"{r['class_entropy_norm']:6.3f} {r['conf']:6.3f} {r['eff_rank']:6.2f} {r['memorization_ratio']:6.3f} "
              f"{(f'{pa:.3f}' if pa is not None else '-'):>8s}")
    print(f"\nsaved runs/metrics_bp{sfx}.json, runs/fig_bp_stack{sfx}.png, runs/fig_bp_planes{sfx}.png")

if __name__ == "__main__":
    main()
