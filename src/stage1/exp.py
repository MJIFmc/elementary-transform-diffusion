"""
实验：把「初等变换」当作扩散模型的加噪过程，检验它是否具备扩散先验所需的性质。
纯 numpy / matplotlib，随机种子固定，结果可复现。输出：fig1–fig4 + summary.json
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261207)
summary = {}

# ---------------------------------------------------------------- 工具
def smiley(n=64):
    """生成一张 n×n 的二值"笑脸"图，作为测试图像。"""
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    s = n / 64
    d.ellipse((8*s, 8*s, 56*s, 56*s), outline=255, width=max(1, int(4*s)))
    d.ellipse((20*s, 22*s, 27*s, 29*s), fill=255)
    d.ellipse((37*s, 22*s, 44*s, 29*s), fill=255)
    d.arc((18*s, 30*s, 46*s, 52*s), start=20, end=160, fill=255, width=max(1, int(4*s)))
    return (np.asarray(img) > 127).astype(float)

def rank_of(A):
    s = np.linalg.svd(A, compute_uv=False)
    tol = max(A.shape) * np.finfo(float).eps * s[0]
    return int((s > tol).sum())

def row_basis(A):
    """行空间的标准正交基（n×r）。"""
    _, _, vh = np.linalg.svd(A, full_matrices=False)
    r = rank_of(A)
    return vh[:r].T

def max_principal_angle_deg(A, B):
    """两个行空间之间的最大主角度（度）。维数不同则返回 nan。"""
    QA, QB = row_basis(A), row_basis(B)
    if QA.shape[1] != QB.shape[1]:
        return float("nan")
    c = np.clip(np.linalg.svd(QA.T @ QB, compute_uv=False), -1, 1)
    return float(np.degrees(np.arccos(c.min())))

def row_projector_distance(A0, A):
    """行空间正交投影矩阵的相对差 ||P(A)-P(A0)||_F / sqrt(rank(A0))，维数不同也能比。"""
    Q0, Q = row_basis(A0), row_basis(A)
    return float(np.linalg.norm(Q @ Q.T - Q0 @ Q0.T) / np.sqrt(Q0.shape[1]))

def gf2_rank(M):
    """GF(2) 上的秩（按位异或消元）。"""
    M = np.asarray(M) > 0
    n = M.shape[1]
    rows = [int("".join("1" if v else "0" for v in r[::-1]), 2) for r in M]
    rk = 0
    for col in range(n):
        piv = next((r for r in range(rk, len(rows)) if (rows[r] >> col) & 1), None)
        if piv is None:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        for r in range(len(rows)):
            if r != rk and (rows[r] >> col) & 1:
                rows[r] ^= rows[rk]
        rk += 1
    return rk

def norm_spec(A):
    s = np.linalg.svd(A, compute_uv=False)
    return s / np.linalg.norm(A)

# ---------------------------------------------------------------- 三种"加噪"
def row_step(A, scale=1.0):
    """随机初等行变换：倍加 / 交换 / 倍乘，再做一次整体归一化（归一化本身也是 n 次倍乘）。"""
    A = A.copy()
    n = A.shape[0]
    i, j = rng.choice(n, 2, replace=False)
    u = rng.random()
    if u < 0.6:
        A[j] += rng.normal() * scale * A[i]
    elif u < 0.8:
        A[[i, j]] = A[[j, i]]
    else:
        A[i] *= rng.choice([-1, 1]) * rng.uniform(0.5, 2.0)
    return A / np.linalg.norm(A)

def givens_step(A, theta_scale=1.0):
    """随机正交行变换（Givens 旋转），保持奇异值不变。"""
    A = A.copy()
    n = A.shape[0]
    i, j = rng.choice(n, 2, replace=False)
    th = rng.uniform(0, 2 * np.pi) * theta_scale
    c, s = np.cos(th), np.sin(th)
    ri, rj = A[i].copy(), A[j].copy()
    A[i], A[j] = c * ri - s * rj, s * ri + c * rj
    return A

def linear_step(A0, t):
    """标准线性扩散（VP / flow-matching 插值）：x_t = α_t x_0 + σ_t ε。"""
    a, s = np.cos(np.pi * t / 2), np.sin(np.pi * t / 2)
    return a * A0 + s * rng.normal(size=A0.shape)

def run_walk(A0, step, snapshots, scale=1.0):
    """逐步加噪，记录快照与累计变换矩阵 P（B_t = P_t A_0）。"""
    A = A0.copy()
    out, P = {}, np.eye(A0.shape[0])
    for t in range(1, max(snapshots) + 1):
        B = step(A, scale)
        # E A = B  ⇔  Aᵀ Eᵀ = Bᵀ
        E = np.linalg.lstsq(A.T, B.T, rcond=None)[0].T
        P = E @ P
        A = B
        if t in snapshots:
            out[t] = (A.copy(), P.copy())
    return out

# ---------------------------------------------------------------- 实验 1：单张图上的三种过程
n = 64
A0 = smiley(n)
snaps = [1, 10, 100, 1000, 5000]
W_row = run_walk(A0, row_step, snaps, scale=1.0)
W_orth = run_walk(A0, givens_step, snaps, scale=1.0)
L_snaps = [0.1, 0.3, 0.5, 0.7, 0.9]
W_lin = {t: (linear_step(A0, t), None) for t in L_snaps}

summary["image"] = {
    "n": n,
    "rank_real": rank_of(A0),
    "rank_gf2": gf2_rank(A0),
    "singular_values_top5": np.linalg.svd(A0, compute_uv=False)[:5].round(4).tolist(),
}
At, P = W_row[5000]
# P 把 A0 的行空间映射到 A_t 的行空间、把补空间打成 0（原图有全零边行，故 P 奇异），重建需用伪逆
summary["row_walk_reconstruction_rel_error_with_P"] = float(
    np.linalg.norm(np.linalg.lstsq(P, At, rcond=None)[0] - A0) / np.linalg.norm(A0))
summary["row_walk_forward_consistency"] = float(np.linalg.norm(P @ A0 - At) / np.linalg.norm(A0))

inv = {"row": [], "orth": [], "lin": []}
for t in snaps:
    A, _ = W_row[t]
    inv["row"].append((t, rank_of(A), max_principal_angle_deg(A0, A), row_projector_distance(A0, A)))
    A, _ = W_orth[t]
    inv["orth"].append((t, rank_of(A), max_principal_angle_deg(A0, A),
                        float(np.abs(np.linalg.svd(A, compute_uv=False) - np.linalg.svd(A0, compute_uv=False)).max()),
                        row_projector_distance(A0, A)))
for t in L_snaps:
    A, _ = W_lin[t]
    inv["lin"].append((t, rank_of(A), max_principal_angle_deg(A0, A), row_projector_distance(A0, A)))
summary["invariants"] = {k: [tuple(float(x) for x in rec) for rec in v] for k, v in inv.items()}
summary["invariant_fields"] = {"row": ["t", "rank", "max_principal_angle_deg", "row_projector_distance"],
                               "orth": ["t", "rank", "max_principal_angle_deg", "max_abs_sv_diff", "row_projector_distance"],
                               "lin": ["t", "rank", "max_principal_angle_deg", "row_projector_distance"]}

# ---------------------------------------------------------------- 图 1
fig, axes = plt.subplots(3, 6, figsize=(15, 7.8))
rows = [("初等行变换\n(倍加/交换/倍乘)", W_row, snaps),
        ("正交行变换\n(Givens 旋转)", W_orth, snaps),
        ("线性扩散\nx_t = α_t x_0 + σ_t ε", W_lin, L_snaps)]
for r, (name, W, grid) in enumerate(rows):
    panels = [A0] + [W[t][0] for t in grid]
    tt = ["t = 0"] + [f"t = {t}" for t in grid]
    for c, (A, tl) in enumerate(zip(panels, tt)):
        ax = axes[r, c]
        A = (A - A.min()) / (A.max() - A.min() + 1e-12)
        ax.imshow(1 - A, cmap="gray", vmin=0, vmax=1)
        ax.set_title(tl, fontsize=10)
        ax.axis("off")
    axes[r, 0].axis("on"); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
    axes[r, 0].set_ylabel(name, fontsize=9)
fig.suptitle("图1  三种「加噪」过程下的 64×64 二值图（每格独立归一化显示；最后一行为 t∈[0,1] 的扩散时刻）", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_processes.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- 图 2：终态奇异值谱
mp_ref = np.mean([norm_spec(rng.normal(size=(n, n))) for _ in range(200)], axis=0)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(norm_spec(A0), "k-", lw=2.2, label="原图 A0 的谱")
ax.plot(norm_spec(W_orth[5000][0]), "r--", lw=1.4, label="正交变换 t=5000（谱逐点不变）")
ax.plot(norm_spec(W_row[5000][0]), "b-.", lw=1.4, label="初等行变换 t=5000（秩不变，谱改变）")
ax.plot(norm_spec(W_lin[0.9][0]), "g:", lw=2.2, label="线性扩散 t=0.9")
ax.plot(mp_ref, color="gray", lw=1, alpha=0.8, label="高斯随机矩阵参考（Marchenko–Pastur）")
ax.set_xlabel("奇异值序号 i"); ax.set_ylabel("σ_i / ‖A‖_F")
ax.set_title("图2  终态奇异值谱：变换类过程的「先验」被原图的谱 / 秩钉死；线性扩散的谱与数据无关", fontsize=10)
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_spectrum.png"), dpi=130)
plt.close(fig)

summary["spectrum_final"] = {
    "orth_vs_A0_maxdiff": float(np.abs(norm_spec(W_orth[5000][0]) - norm_spec(A0)).max()),
    "row_vs_A0_maxdiff": float(np.abs(norm_spec(W_row[5000][0]) - norm_spec(A0)).max()),
    "lin_vs_A0_maxdiff": float(np.abs(norm_spec(W_lin[0.9][0]) - norm_spec(A0)).max()),
    "row_rank_final": rank_of(W_row[5000][0]),
}

# ---------------------------------------------------------------- 图 3：不变量
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
tt = [0] + snaps
axes[0].plot(tt, [rank_of(A0)] + [x[1] for x in inv["row"]], "o-", label="初等行变换")
axes[0].plot(tt, [rank_of(A0)] + [x[1] for x in inv["orth"]], "s--", label="正交变换")
axes[0].plot([0] + L_snaps, [rank_of(A0)] + [x[1] for x in inv["lin"]], "^:", label="线性扩散")
axes[0].set_xscale("symlog", linthresh=1); axes[0].set_xlabel("t"); axes[0].set_ylabel("rank(A_t)")
axes[0].set_title("秩"); axes[0].legend(fontsize=8)
axes[1].plot(tt, [0.0] + [x[3] for x in inv["row"]], "o-", label="初等行变换")
axes[1].plot(tt, [0.0] + [x[4] for x in inv["orth"]], "s--", label="正交变换")
axes[1].plot([0] + L_snaps, [0.0] + [x[3] for x in inv["lin"]], "^:", label="线性扩散")
axes[1].set_xscale("symlog", linthresh=1); axes[1].set_xlabel("t")
axes[1].set_ylabel("行空间投影矩阵的相对差 ‖P_t−P_0‖_F/√r")
axes[1].set_title("行空间偏移（变换类 <1e-5，为数值误差）"); axes[1].legend(fontsize=8)
fig.suptitle("图3  变换类过程的行空间 / 秩永远不变；线性扩散立刻离开原行空间", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_invariants.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- 实验 2：线性 MMSE 能从"加噪图"恢复多少信息
def random_blob(n=16):
    k = rng.integers(2, 5)
    yy, xx = np.mgrid[0:n, 0:n]
    f = np.zeros((n, n))
    for _ in range(k):
        cx, cy = rng.uniform(0, n, 2)
        s = rng.uniform(n / 8, n / 3)
        f += rng.normal() * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    return (f > np.quantile(f, rng.uniform(0.3, 0.7))).astype(float)

def r2_linear_mmse(X, Y, lam=1e-3):
    """岭回归 X→Y（正则强度按 X 的尺度自适应），返回测试集 R²。"""
    ntr = int(0.7 * len(X))
    Xtr, Xte, Ytr, Yte = X[:ntr], X[ntr:], Y[:ntr], Y[ntr:]
    mu = Ytr.mean(0)
    G = Xtr.T @ Xtr
    G += lam * (np.trace(G) / G.shape[0]) * np.eye(G.shape[0])
    W = np.linalg.solve(G, Xtr.T @ (Ytr - mu))
    pred = Xte @ W + mu
    return float(1 - ((Yte - pred) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())

m, N = 16, 3000
data = np.stack([random_blob(m) for _ in range(N)])
Y = data.reshape(N, -1)
summary["blob_ranks"] = {"real_rank_hist": np.bincount([rank_of(a) for a in data]).tolist(),
                         "gf2_rank_hist": np.bincount([gf2_rank(a) for a in data]).tolist()}

grid_walk = [1, 2, 5, 10, 20, 50, 100, 300, 1000]
grid_lin = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def corrupt_all(scheme, grid):
    """对整个数据集单程加噪，返回 {t: X_t (N×m²)}。"""
    if scheme == "lin":
        return {t: np.stack([linear_step(a, t).reshape(-1) for a in data]) for t in grid}
    step = {"row": lambda a: row_step(a, 1.0),
            "orth": lambda a: givens_step(a, 1.0),
            "orth_small": lambda a: givens_step(a, 0.002)}[scheme]
    out = {t: np.empty((N, m * m)) for t in grid}
    for k, a in enumerate(data):
        x = a
        for t in range(1, max(grid) + 1):
            x = step(x)
            if t in out:
                out[t][k] = x.reshape(-1)
    return out

def spectrum_distance(X):
    """数据集奇异值谱到高斯参考谱的平均相对距离（0 = 与数据无关的通用谱）。"""
    idx = rng.choice(len(X), size=min(200, len(X)), replace=False)
    return float(np.mean([np.linalg.norm(norm_spec(X[i].reshape(m, m)) - mp_ref[:m]) / np.linalg.norm(mp_ref[:m])
                          for i in idx]))

mp_ref16 = np.mean([norm_spec(rng.normal(size=(m, m))) for _ in range(400)], axis=0)
# 用 16×16 的参考谱替换
_ref_backup = mp_ref
mp_ref = mp_ref16

R2 = {"row": [], "orth": [], "orth_small": [], "lin": []}
SD = {"row": [], "orth": [], "orth_small": [], "lin": []}
for scheme in ["row", "orth", "orth_small"]:
    Xs = corrupt_all(scheme, grid_walk)
    for t in grid_walk:
        R2[scheme].append((t, r2_linear_mmse(Xs[t], Y)))
        SD[scheme].append((t, spectrum_distance(Xs[t])))
Xs = corrupt_all("lin", grid_lin)
for t in grid_lin:
    R2["lin"].append((t, r2_linear_mmse(Xs[t], Y)))
    SD["lin"].append((t, spectrum_distance(Xs[t])))
R2["identity"] = [(0, r2_linear_mmse(Y.copy(), Y))]
R2["pure_noise"] = [(0, r2_linear_mmse(rng.normal(size=Y.shape), Y))]
SD["data"] = [(0, spectrum_distance(Y))]
summary["R2"] = {k: [(float(a), round(float(b), 4)) for a, b in v] for k, v in R2.items()}
summary["spectrum_distance"] = {k: [(float(a), round(float(b), 4)) for a, b in v] for k, v in SD.items()}

# ---------------------------------------------------------------- 图 4：信息量 vs 先验简化
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
styles = {"row": ("o-", "初等行变换（步长 1）"), "orth": ("s--", "正交变换（大角度）"),
          "orth_small": ("d-.", "正交变换（微角度 ≈0.7°）"), "lin": ("^:", "线性扩散（横轴 t×1000）")}
for k, (st, lb) in styles.items():
    xs = [a * 1000 if k == "lin" else a for a, _ in R2[k]]
    axes[0].plot(xs, [b for _, b in R2[k]], st, label=lb)
    xs = [a * 1000 if k == "lin" else a for a, _ in SD[k]]
    axes[1].plot(xs, [b for _, b in SD[k]], st, label=lb)
axes[0].axhline(0, color="gray", lw=0.8)
axes[0].axhline(R2["pure_noise"][0][1], color="red", lw=0.8, ls="--", label="纯噪声基线（≤0 即信息为零）")
axes[0].set_xscale("symlog", linthresh=1); axes[0].set_xlim(0.5, None); axes[0].set_xlabel("加噪步数 t（线性扩散为 t×1000）")
axes[0].set_ylabel("线性 MMSE 测试集 R²（从加噪图恢复原图）")
axes[0].set_title("还剩多少信息"); axes[0].legend(fontsize=8)
axes[1].axhline(SD["data"][0][1], color="k", lw=1, ls="--", label="原始数据的谱距离")
axes[1].axhline(0, color="gray", lw=0.8)
axes[1].set_xscale("symlog", linthresh=1); axes[1].set_xlim(0.5, None); axes[1].set_xlabel("加噪步数 t（线性扩散为 t×1000）")
axes[1].set_ylabel("数据集谱与高斯参考谱的相对距离（0 = 通用先验）")
axes[1].set_title("先验被简化了多少"); axes[1].legend(fontsize=8)
fig.suptitle("图4  16×16 二值随机图形数据集（N=3000）：变换类过程要么瞬间丢失信息，要么永远不简化先验；线性扩散两者兼得", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_r2.png"), dpi=130); plt.close(fig)

mp_ref = _ref_backup

# ---------------------------------------------------------------- 信息量账本
summary["budget_n64"] = {
    "image_bits_binary": n * n,
    "rank_bits": float(np.log2(n + 1)),
    "PQ_float_params": 2 * n * n,
    "standard_form_nonzero_entries": int(rank_of(A0)),
}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
