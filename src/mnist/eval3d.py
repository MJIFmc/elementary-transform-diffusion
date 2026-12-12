"""三维张量评估：python eval3d.py --data cifar --mode slab --n_gen 500"""
import argparse, json, os
import numpy as np
import torch
from model3d import SmallUNet3D
from processes3d import Tensor3DProcess
from common import set_seed, get_device
from metrics_gray import gray_metrics, save_grid, load_ref, ROOT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--mode", required=True, choices=["slab", "fiber", "level", "bits_slab"])
    ap.add_argument("--n_gen", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args(); dev = get_device(); set_seed(args.seed)
    ck = torch.load(os.path.join(ROOT, "ckpt", f"t3d_{args.data}_{args.mode}.pt"), map_location=dev)
    H, G = ck["H"], ck["G"]
    proc = Tensor3DProcess(args.mode, device=dev, H=H, G=G)
    model = SmallUNet3D(proc.in_ch, proc.out_ch).to(dev)
    model.load_state_dict(ck["ema"]); model.eval()
    set_seed(args.seed + 1)
    gen = proc.sample(model, args.n_gen).cpu().numpy()
    real, val = load_ref(args.data, "bits8" if args.mode.startswith("bits") else "K16")
    r = gray_metrics(gen, real, val, args.data, dev, f"3D-{args.mode}")
    lf = os.path.join(ROOT, "runs", f"loss_t3d_{args.data}_{args.mode}.csv")
    if os.path.exists(lf):
        ce = float(np.loadtxt(lf)[-1000:].mean())
        r["train_ce"] = ce; r["ce_over_lnK"] = float(ce / np.log(2 if args.mode.startswith("bits") else 16))
    print(json.dumps(r, ensure_ascii=False))
    json.dump(r, open(os.path.join(ROOT, "runs", f"metrics_t3d_{args.data}_{args.mode}.json"), "w"),
              ensure_ascii=False, indent=2)
    save_grid(os.path.join(ROOT, "runs", f"summary_t3d_{args.data}_{args.mode}.png"), real, gen,
              f"{args.data} 真实", f"3D-{args.mode} 生成")
    print(f"saved runs/metrics_t3d_{args.data}_{args.mode}.json")

if __name__ == "__main__":
    main()
