"""无人值守队列的补充诊断：
1) MNIST 重影指标：中间灰度占比 + 平面一致率（真实 / 独立 BP4 / 3D 联合位平面 / 条件链）
2) CIFAR 条件链的记忆分析：最近邻命中了哪些训练图、top-3 占比
"""
import json, os
import numpy as np
import torch
from model import SmallUNet
from model3d import SmallUNet3D
from processes import RowAbsorbProcess
from processes3d import Tensor3DProcess
from processes_ext import ChainPlaneProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load2d(proc, path, dev):
    m = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev)["ema"]); m.eval()
    return m

def ghost_stats(v16):
    """v16: (N,H,W) 0..15。返回中间灰度占比（1..14 占非零像素的比例）与平面一致率。"""
    v = v16.astype(np.int64)
    nz = (v >= 1).sum(axis=(1, 2)).clip(min=1)
    inter = ((v >= 1) & (v <= 14)).sum(axis=(1, 2)) / nz
    b = [((v >> k) & 1) for k in range(4)]
    agree = np.mean([(b[i] == b[j]).mean() for i in range(4) for j in range(i + 1, 4)])
    return {"inter_frac": float(inter.mean()), "plane_agreement": float(agree),
            "density": float(v.mean() / 15.0)}

def main():
    dev = get_device(); n = 200
    out = {}
    # ---------- MNIST ----------
    H = 28
    real = np.load(os.path.join(ROOT, "data", "k", "mnist_K16.npz"))["train_x"][:n]
    out["mnist_real"] = ghost_stats(real)
    set_seed(7)
    p7 = RowAbsorbProcess("rowA", device=dev, H=H)
    planes = {k: p7.sample(load2d(p7, os.path.join(ROOT, "ckpt", f"bp_mnist_bin_p{k}.pt"), dev), n)
              for k in (4, 5, 6, 7)}
    out["mnist_bp4_independent"] = ghost_stats(
        sum(planes[k] * (2 ** (k - 4)) for k in (4, 5, 6, 7)).cpu().numpy()[:, 0])
    set_seed(7)
    ck = torch.load(os.path.join(ROOT, "ckpt", "t3d_mnist_bits_slab.pt"), map_location=dev)
    pr = Tensor3DProcess("bits_slab", device=dev, H=ck["H"], G=ck["G"])
    m3 = SmallUNet3D(pr.in_ch, pr.out_ch).to(dev); m3.load_state_dict(ck["ema"]); m3.eval()
    g = pr.sample(m3, n).cpu().numpy()                                   # [0,1]
    out["mnist_3d_bits_slab"] = ghost_stats(np.round(g * 255).astype(np.int64) >> 4)
    set_seed(7)
    ch = {7: p7.sample(load2d(p7, os.path.join(ROOT, "ckpt", "bp_mnist_bin_p7.pt"), dev), n)}
    for k in (6, 5, 4):
        prc = ChainPlaneProcess(device=dev, H=H, n_ctx=7 - k)
        mk = load2d(prc, os.path.join(ROOT, "ckpt", f"ext_mnist_chain_p{k}.pt"), dev)
        ch[k] = prc.sample(mk, [ch[j] for j in range(7, k, -1)])
    out["mnist_chain"] = ghost_stats(
        sum(ch[k] * (2 ** (k - 4)) for k in (4, 5, 6, 7)).cpu().numpy()[:, 0])

    # ---------- CIFAR 条件链记忆分析 ----------
    H = 32
    ref = np.load(os.path.join(ROOT, "data", "bp", "cifar_ref.npz"))
    tr8, va8 = ref["train8"].astype(np.float32) / 255.0, ref["val8"].astype(np.float32) / 255.0
    set_seed(7)
    p7c = RowAbsorbProcess("rowA", device=dev, H=H)
    cc = {7: p7c.sample(load2d(p7c, os.path.join(ROOT, "ckpt", "bp_bin_p7.pt"), dev), n)}
    for k in (6, 5, 4):
        prc = ChainPlaneProcess(device=dev, H=H, n_ctx=7 - k)
        mk = load2d(prc, os.path.join(ROOT, "ckpt", f"ext_cifar_chain_p{k}.pt"), dev)
        cc[k] = prc.sample(mk, [cc[j] for j in range(7, k, -1)])
    gen = (sum(cc[k] * (2 ** (k - 4)) for k in (4, 5, 6, 7)) / 15.0).cpu().numpy()[:, 0]
    T = tr8.reshape(len(tr8), -1)
    idx, dg = [], []
    for x in gen:
        d = np.abs(T - x.reshape(1, -1)).mean(1)
        j = int(d.argmin()); idx.append(j); dg.append(float(d[j]))
    dv = [float(np.abs(T - x.reshape(1, -1)).mean(1).min()) for x in va8[:n]]
    cnt = np.bincount(np.array(idx), minlength=len(tr8))
    top = np.sort(cnt)[::-1][:3].sum() / len(idx)
    out["cifar_chain_memory"] = {
        "gen_nn_l1": float(np.mean(dg)), "val_nn_l1": float(np.mean(dv)),
        "memo_ratio": float(np.mean(dv) / np.mean(dg)),
        "distinct_train_images_hit": int((cnt > 0).sum()), "n_gen": n,
        "top3_share": float(top), "train_size": int(len(tr8))}
    json.dump(out, open(os.path.join(ROOT, "runs", "metrics_diag_unattended.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
