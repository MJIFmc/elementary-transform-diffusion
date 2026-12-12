"""二维扩展训练：python train_ext.py --data cifar --scheme gauss|maskK|chain [--plane 6] --steps 8000"""
import argparse, os, time
import numpy as np
import torch
from model import SmallUNet
from processes_ext import GaussianGrayProcess, PixelMaskCategoricalProcess, PixelMaskOneHotProcess, ChainPlaneProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--scheme", required=True, choices=["gauss", "maskK", "maskK_oh", "chain"])
    ap.add_argument("--plane", type=int, default=6, help="chain：当前平面 k（上下文为 k+1..7）")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    root = args.root
    if args.scheme == "gauss":
        d = np.load(os.path.join(root, "data", "k", f"{args.data}_K256.npz"))
        tr = torch.from_numpy(d["train_x"].astype(np.float32) / 255.0).unsqueeze(1).to(dev)
        proc = GaussianGrayProcess(device=dev, H=tr.shape[-1])
        tag = f"{args.data}_gauss"
    elif args.scheme in ("maskK", "maskK_oh"):
        d = np.load(os.path.join(root, "data", "k", f"{args.data}_K16.npz"))
        tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
        cls = PixelMaskOneHotProcess if args.scheme == "maskK_oh" else PixelMaskCategoricalProcess
        proc = cls(device=dev, H=tr.shape[-1], K=16)
        tag = f"{args.data}_{args.scheme}"
    else:
        k = args.plane
        d = np.load(os.path.join(root, "data", "bp", f"{args.data}_ref.npz"))
        x8 = torch.from_numpy(d["train8"]).long().to(dev)
        ctx_idx = list(range(7, k, -1))                       # 更高位平面
        tr = ((x8 >> k) & 1).float().unsqueeze(1)             # (N,1,H,W)
        ctx_all = [((x8 >> j) & 1).float() for j in ctx_idx]   # 每项 (N,H,W)
        proc = ChainPlaneProcess(device=dev, H=tr.shape[-1], n_ctx=len(ctx_idx))
        tag = f"{args.data}_chain_p{k}"
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    print(f"[ext-{tag}] N={tr.shape[0]} in={proc.in_ch} out={proc.out_ch} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(model, 0.999)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, tr.shape[0], (args.batch,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            if args.scheme == "chain":
                loss = proc.loss(model, tr[ix], [c[ix] for c in ctx_all])
            else:
                loss = proc.loss(model, tr[ix])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update(model)
        losses.append(float(loss.item()))
        if step % 2000 == 0:
            print(f"[ext-{tag}] step {step} loss {np.mean(losses[-1000:]):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "data": args.data, "scheme": args.scheme, "plane": args.plane},
               os.path.join(root, "ckpt", f"ext_{tag}.pt"))
    np.savetxt(os.path.join(root, "runs", f"loss_ext_{tag}.csv"), np.asarray(losses), delimiter=",")
    print(f"[ext-{tag}] done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
