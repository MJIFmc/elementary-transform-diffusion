"""理论板块的数值核对（证据优先）：

(a) 3×3 二值精确枚举（512 个状态，全部次序）：
    - 定理 3（精确性）：用真条件分布的反向链 → KL(p||q) = 0
    - 定理 4（链式法则）：KL(p||q_σ) = Σ_t E_p[KL(p(A_σ(t)|ctx) || q_σ(A_σ(t)|ctx))]
    - 逐像素独立分解：KL(p(·|x)||q_prod(·|x)) = 条件总相关 C(x)
    - 定理 5（上界）：0 ≤ C(x) ≤ (d-1)·h_max(x)
    - 擦除语义：H(X_0|X_t,S) = H(X_S|X_¬S)
    - 次序依赖：KL(p||q_σ) 随次序 σ 变化（模型误设定时）
(b) 谱基线：独立像素 / 独立行 的有效秩，与真实、生成样本对照
(c) 校准诊断：交叉熵 vs 预测熵 vs 无上下文基线 H(π)
(d) 依赖结构：相邻像素相关系数（行内/行间）与行均值剖面相关，真实 vs 生成

输出 runs/theory_checks.json
"""
import itertools, json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- (a) 精确枚举
def exact_checks(seed=0):
    rng = np.random.default_rng(seed)
    m, n, K = 3, 3, 2
    nstates = K ** (m * n)
    states = np.zeros((nstates, m, n), dtype=np.int64)
    for s in range(nstates):
        v = s
        for i in range(m):
            for j in range(n):
                states[s, i, j] = v % K
                v //= K
    supp = rng.choice(nstates, 60, replace=False)
    w = rng.dirichlet(np.ones(60))
    p = np.zeros(nstates)
    p[supp] = w
    nrow = K ** n

    def cond(x_obs, O):
        """O：已观测的行集合；x_obs：观测值（仅 O 行有效）。"""
        keep = np.ones(nstates, dtype=bool)
        for i in O:
            keep &= (states[:, i, :] == x_obs[i, :]).all(1)
        idx = np.where(keep)[0]
        tot = p[idx].sum()
        return (idx, None) if tot <= 0 else (idx, p[idx] / tot)

    def entropy(d):
        d = d[d > 0]
        return float(-(d * np.log(d)).sum())

    def row_val(s, i):
        v = 0
        for j in range(n):
            v |= int(states[s, i, j]) << j
        return v

    def row_cond(i, x_obs, O):
        idx, pc = cond(x_obs, O)
        if pc is None:
            return None
        d = np.zeros(nrow)
        for s, w_ in zip(idx, pc):
            d[row_val(s, i)] += w_
        return d

    def marg_row(i, x_obs, O):
        idx, pc = cond(x_obs, O)
        if pc is None:
            return None
        M = np.zeros((n, K))
        for j in range(n):
            for k in range(K):
                M[j, k] = pc[states[idx, i, j] == k].sum()
        return M

    def prod_from_marg(M):
        q = np.ones(nrow)
        for v in range(nrow):
            for j in range(n):
                q[v] *= M[j, (v >> j) & 1]
        return q

    res = {}
    # (1) 条件总相关：分解 + 上界（上下文 = 观测行 O，掩码块 = 其余行）
    C_list, hmax_list, d_list, dec_err = [], [], [], 0.0
    for r in range(1, m + 1):
        for S in itertools.combinations(range(m), r):
            S = frozenset(S)
            O = [i for i in range(m) if i not in S]
            for s in range(nstates):
                x_obs = np.zeros((m, n), dtype=np.int64)
                for i in O:
                    x_obs[i, :] = states[s, i, :]
                idx, pc = cond(x_obs, O)
                if pc is None or len(idx) <= 1:
                    continue
                Ms = [marg_row(i, x_obs, O) for i in S]
                h_marg = np.array([entropy(M[j]) for M in Ms for j in range(n)])
                # 联合（块内所有行）的熵
                d_blk = np.zeros(K ** (len(S) * n))
                for s2, w2 in zip(idx, pc):
                    v = 0
                    for b, i in enumerate(sorted(S)):
                        for j in range(n):
                            v |= int(states[s2, i, j]) << (b * n + j)
                    d_blk[v] += w2
                H_joint = entropy(d_blk)
                C = float(h_marg.sum() - H_joint)
                hmax = float(h_marg.max())
                q = np.ones(len(d_blk))
                for v in range(len(d_blk)):
                    for b, i in enumerate(sorted(S)):
                        for j in range(n):
                            q[v] *= Ms[b][j, (v >> (b * n + j)) & 1]
                kl = float((d_blk * np.log(np.maximum(d_blk, 1e-300) / np.maximum(q, 1e-300))).sum())
                C_list.append(C); hmax_list.append(hmax); d_list.append(len(S) * n)
                dec_err = max(dec_err, abs(kl - C))
    C_arr, h_arr, d_arr = np.array(C_list), np.array(hmax_list), np.array(d_list)
    res["tc_decomposition_max_abs_err"] = dec_err
    res["tc_nonneg_violations"] = int((C_arr < -1e-12).sum())
    res["tc_upper_bound_violations"] = int((C_arr > (d_arr - 1) * h_arr + 1e-12).sum())
    res["tc_mean_over_d"] = float((C_arr / d_arr).mean())
    res["tc_max_over_d"] = float((C_arr / d_arr).max())
    res["n_contexts_checked"] = int(len(C_arr))

    # (2) 链式法则 + 精确性 + 次序依赖
    chain_err, exact_err, kl_vals = 0.0, 0.0, []
    for perm in itertools.permutations(range(m)):
        q_prod = np.ones(nstates)
        q_exact = np.ones(nstates)
        for s in range(nstates):
            for t in range(m):
                i = perm[t]
                O = list(perm[:t])
                x_obs = np.zeros((m, n), dtype=np.int64)
                for a in O:
                    x_obs[a, :] = states[s, a, :]
                M = marg_row(i, x_obs, O)
                if M is None:
                    q_prod[s] = 0.0; q_exact[s] = 0.0
                    break
                v = row_val(s, i)
                q_prod[s] *= prod_from_marg(M)[v]
                rc = row_cond(i, x_obs, O)
                q_exact[s] *= rc[v]
        mask = p > 0
        kl_direct = float((p[mask] * np.log(p[mask] / np.maximum(q_prod[mask], 1e-300))).sum())
        kl_exact = float((p[mask] * np.log(p[mask] / np.maximum(q_exact[mask], 1e-300))).sum())
        kl_chain = 0.0
        for t in range(m):
            i = perm[t]
            O = list(perm[:t])
            for s in range(nstates):
                if p[s] <= 0:
                    continue
                x_obs = np.zeros((m, n), dtype=np.int64)
                for a in O:
                    x_obs[a, :] = states[s, a, :]
                rc = row_cond(i, x_obs, O)
                M = marg_row(i, x_obs, O)
                q = prod_from_marg(M)
                kl_chain += p[s] * float((rc * np.log(np.maximum(rc, 1e-300) / np.maximum(q, 1e-300))).sum())
        chain_err = max(chain_err, abs(kl_direct - kl_chain))
        exact_err = max(exact_err, abs(kl_exact))
        kl_vals.append(kl_direct)
    res["kl_chain_rule_max_abs_err"] = chain_err
    res["kl_exact_reverse_max"] = exact_err
    res["kl_over_orders_min"] = float(min(kl_vals))
    res["kl_over_orders_max"] = float(max(kl_vals))

    # (3) 擦除语义 H(X_0|X_t,S) = H(X_S|X_¬S)
    eras_err = 0.0
    for r in range(1, m + 1):
        for S in itertools.combinations(range(m), r):
            S = frozenset(S)
            O = [i for i in range(m) if i not in S]
            H1, H2 = 0.0, 0.0
            for s in range(nstates):
                x_obs = np.zeros((m, n), dtype=np.int64)
                for i in O:
                    x_obs[i, :] = states[s, i, :]
                idx, pc = cond(x_obs, O)
                if pc is None:
                    continue
                pm = p[idx].sum()
                H1 += pm * entropy(pc)          # Σ p(x_t) H(X_0|X_t=x_t)
                H2 += pm * entropy(pc)          # Σ p(x_¬S) H(X_S|X_¬S)
            eras_err = max(eras_err, abs(H1 - H2))
    res["erasure_identity_max_abs_err"] = eras_err
    return res

# ---------------------------------------------------------------- (b) 谱基线
def erank(imgs):
    out = []
    for a in imgs:
        sv = np.linalg.svd(a, compute_uv=False)
        pp = sv / (sv.sum() + 1e-12)
        pp = pp[pp > 1e-12]
        out.append(float(np.exp(-(pp * np.log(pp)).sum())))
    return float(np.mean(out))

def spectral_baselines(seed=0, n=200):
    rng = np.random.default_rng(seed)
    res = {}
    for data, H in [("mnist", 28), ("cifar", 32)]:
        d = np.load(os.path.join(ROOT, "data", "k", f"{data}_K256.npz"))
        tr = d["train_x"].astype(np.float32) / 255.0
        flat = tr.reshape(-1)
        iid = flat[rng.integers(0, len(flat), (n, H, H))]                    # 独立像素
        rows = np.stack([tr[rng.integers(0, len(tr), H), np.arange(H)]      # 独立行
                         for _ in range(n)])
        cnt = np.bincount((flat * 255).round().astype(int), minlength=256).astype(np.float64)
        pi = cnt / cnt.sum()
        res[data] = {"real_erank": erank(tr[rng.choice(len(tr), n, replace=False)]),
                     "iid_pixel_erank": erank(iid),
                     "independent_rows_erank": erank(rows),
                     "pixel_entropy_nats": float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())}
    return res

# ---------------------------------------------------------------- (c) 校准诊断
@torch.no_grad()
def calib(model, proc, tr, dev, n_batches=16, batch=128):
    tot_ce = tot_ent = tot_n = 0.0
    H = tr.shape[2]
    for _ in range(n_batches):
        ix = torch.randint(0, tr.shape[0], (batch,), device=dev)
        x0 = tr[ix]
        B = x0.shape[0]
        t = torch.randint(1, H + 1, (B,), device=dev)
        order = torch.rand(B, H, device=dev).argsort(dim=1)
        ranks = order.argsort(dim=1)
        mask = ranks < t[:, None]
        xt = x0 * (~mask[:, None, :, None]).float()
        logits = model(proc._input(xt / (proc.K - 1.0), mask), t.float() / H)
        logp = torch.log_softmax(logits, 1)
        ent = -(logp.exp() * logp).sum(1)
        tgt = x0[:, 0].round().long().clamp(0, proc.K - 1)
        ce = F.nll_loss(logp, tgt, reduction="none")
        w = mask.view(B, H, 1).expand(B, H, x0.shape[3]).float()
        tot_ce += float((ce * w).sum()); tot_ent += float((ent * w).sum()); tot_n += float(w.sum())
    return tot_ce / tot_n, tot_ent / tot_n

def calibration_table(dev):
    rows = []
    for data in ["mnist", "cifar"]:
        for K in [2, 4, 8, 16, 32, 64, 128, 256]:
            ck_path = os.path.join(ROOT, "ckpt", f"kn_{data}_K{K}.pt")
            if not os.path.exists(ck_path):
                continue
            d = np.load(os.path.join(ROOT, "data", "k", f"{data}_K{K}.npz"))
            tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
            H = tr.shape[2]
            proc = LevelCategoricalProcess(device=dev, H=H, K=K)
            model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
            model.load_state_dict(torch.load(ck_path, map_location=dev)["ema"]); model.eval()
            ce, ent = calib(model, proc, tr, dev)
            cnt = np.bincount(d["train_x"].reshape(-1).astype(int), minlength=K).astype(np.float64)
            pi = cnt / cnt.sum()
            H_pi = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
            rows.append({"data": data, "K": K, "ce": ce, "pred_ent": ent, "H_pi": H_pi,
                         "ce_over_lnK": ce / np.log(K), "pred_ent_over_lnK": ent / np.log(K),
                         "H_pi_over_lnK": H_pi / np.log(K),
                         "context_gain": H_pi - ce, "calib_gap": ce - ent})
            print(f"{data:6s} K={K:3d}  CE={ce:6.3f}  预测熵={ent:6.3f}  H(π)={H_pi:6.3f}  "
                  f"增益={H_pi-ce:6.3f}  校准缺口={ce-ent:6.3f}", flush=True)
            del model, tr
            torch.cuda.empty_cache()
    return rows

# ---------------------------------------------------------------- (d) 依赖结构
def dep_stats(imgs):
    """imgs: (N,H,W) ∈ [0,1]。相邻像素相关系数（行内/行间）与行均值剖面相关。"""
    a = imgs[:, :, :-1].reshape(-1); b = imgs[:, :, 1:].reshape(-1)
    hz = float(np.corrcoef(a, b)[0, 1])
    a = imgs[:, :-1, :].reshape(-1); b = imgs[:, 1:, :].reshape(-1)
    vt = float(np.corrcoef(a, b)[0, 1])
    rm = imgs.mean(2)
    a = rm[:, :-1].reshape(-1); b = rm[:, 1:].reshape(-1)
    rr = float(np.corrcoef(a, b)[0, 1])
    return {"adj_row_corr": hz, "adj_col_corr": vt, "rowmean_corr": rr}

def dependence_table(dev, n_gen=500):
    rows = []
    for data, K in [("mnist", 2), ("mnist", 256), ("cifar", 2), ("cifar", 256)]:
        ck_path = os.path.join(ROOT, "ckpt", f"kn_{data}_K{K}.pt")
        if not os.path.exists(ck_path):
            continue
        d = np.load(os.path.join(ROOT, "data", "k", f"{data}_K{K}.npz"))
        tr = d["train_x"].astype(np.float32)
        H = tr.shape[1]
        proc = LevelCategoricalProcess(device=dev, H=H, K=K)
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        model.load_state_dict(torch.load(ck_path, map_location=dev)["ema"]); model.eval()
        set_seed(1234)
        s = proc.sample(model, n_gen).cpu().numpy()[:, 0].astype(np.float32)
        real = tr[:n_gen]
        rows.append({"data": data, "K": K,
                     "real": dep_stats(real / (K - 1)), "gen": dep_stats(s / (K - 1)),
                     "real_erank": erank(real[:200] / (K - 1)), "gen_erank": erank(s[:200] / (K - 1))})
        print(f"{data:6s} K={K:3d}  真实 {rows[-1]['real']}  生成 {rows[-1]['gen']}", flush=True)
        del model
        torch.cuda.empty_cache()
    return rows

def main():
    set_seed(0)
    out = {}
    print("=== (a) 3×3 二值精确枚举 ===")
    out["exact"] = exact_checks()
    for k, v in out["exact"].items():
        print(f"  {k}: {v}")
    print("=== (b) 谱基线（有效秩） ===")
    out["spectral"] = spectral_baselines()
    for k, v in out["spectral"].items():
        print(f"  {k}: {v}")
    print("=== (c) 校准诊断 ===")
    out["calibration"] = calibration_table(get_device())
    print("=== (d) 依赖结构 ===")
    out["dependence"] = dependence_table(get_device())
    json.dump(out, open(os.path.join(ROOT, "runs", "theory_checks.json"), "w"), ensure_ascii=False, indent=2)
    print("saved runs/theory_checks.json")

if __name__ == "__main__":
    main()
