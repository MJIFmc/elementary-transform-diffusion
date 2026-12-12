"""二维扩展评估：python eval_ext.py --data cifar --scheme gauss|maskK|chain --n_gen 500

chain：p7 用已有的独立平面模型（bp_*_bin_p7.pt），p6/p5/p4 用条件链模型，堆叠成 16 级。
"""
import argparse, json, os
import numpy as np
import torch
from model import SmallUNet
from processes import RowAbsorbProcess
from processes_ext import GaussianGrayProcess, PixelMaskCategoricalProcess, PixelMaskOneHotProcess, ChainPlaneProcess
from common import set_seed, get_device
from metrics_gray import gray_metrics, save_grid, load_ref, ROOT

def load_model(proc, path, dev):
    m = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev)["ema"]); m.eval()
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--scheme", required=True, choices=["gauss", "maskK", "maskK_oh", "chain"])
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed + 1)
    data = args.data
    set_seed(args.seed + 1)
    if args.scheme == "gauss":
        real, val = load_ref(data, "K256")
        H = real.shape[1]
        proc = GaussianGrayProcess(device=dev, H=H)
        m = load_model(proc, os.path.join(ROOT, "ckpt", f"ext_{data}_gauss.pt"), dev)
        gen = proc.sample(m, args.n_gen).cpu().numpy()[:, 0]
        tag = f"{data}_gauss"; name = "DDPM（连续灰度基线）"
        lf = os.path.join(ROOT, "runs", f"loss_ext_{tag}.csv"); lnk = None
    elif args.scheme in ("maskK", "maskK_oh"):
        real, val = load_ref(data, "K16")
        H = real.shape[1]
        cls = PixelMaskOneHotProcess if args.scheme == "maskK_oh" else PixelMaskCategoricalProcess
        proc = cls(device=dev, H=H, K=16)
        m = load_model(proc, os.path.join(ROOT, "ckpt", f"ext_{data}_{args.scheme}.pt"), dev)
        gen = proc.sample(m, args.n_gen).cpu().numpy()[:, 0] / 15.0
        tag = f"{data}_{args.scheme}"
        name = "逐像素掩码 + one-hot 内容" if args.scheme == "maskK_oh" else "逐像素掩码 + 16 类头（标量内容）"
        lf = os.path.join(ROOT, "runs", f"loss_ext_{tag}.csv"); lnk = float(np.log(16))
    else:
        real, val = load_ref(data, "K16")
        H = real.shape[1]
        tagp = "bin_p7" if data == "cifar" else f"{data}_bin_p7"
        p7 = RowAbsorbProcess("rowA", device=dev, H=H)
        m7 = load_model(p7, os.path.join(ROOT, "ckpt", f"bp_{tagp}.pt"), dev)
        planes = {7: p7.sample(m7, args.n_gen)}                       # (n,1,H,H)
        for k in (6, 5, 4):
            n_ctx = 7 - k
            pr = ChainPlaneProcess(device=dev, H=H, n_ctx=n_ctx)
            mk = load_model(pr, os.path.join(ROOT, "ckpt", f"ext_{data}_chain_p{k}.pt"), dev)
            ctx = [planes[j] for j in range(7, k, -1)]
            planes[k] = pr.sample(mk, ctx)
        v16 = sum(planes[k] * (2 ** (k - 4)) for k in (4, 5, 6, 7))
        gen = (v16 / 15.0).cpu().numpy()[:, 0]
        tag = f"{data}_chain"; name = "按位条件链（p7→p6→p5→p4，16 级）"
        lf = None; lnk = None
    r = gray_metrics(gen, real, val, data, dev, name)
    r["scheme"] = args.scheme; r["data"] = data
    if lf and os.path.exists(lf):
        ce = float(np.loadtxt(lf)[-1000:].mean()); r["train_ce"] = ce
        if lnk: r["ce_over_lnK"] = float(ce / lnk)
    print(json.dumps(r, ensure_ascii=False))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_ext_{tag}.json"), "w"), ensure_ascii=False, indent=2)
    save_grid(os.path.join(ROOT, "runs", f"summary_ext_{tag}.png"), real, gen, f"{data} 真实", f"{name} 生成")
    print(f"saved runs/metrics_ext_{tag}.json")

if __name__ == "__main__":
    main()
