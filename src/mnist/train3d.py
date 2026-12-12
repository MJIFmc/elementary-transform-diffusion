"""三维张量训练：python train3d.py --data cifar --mode slab --steps 6000"""
import argparse, os, time
import numpy as np
import torch
from model3d import SmallUNet3D
from processes3d import Tensor3DProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--mode", required=True, choices=["slab", "fiber", "level", "bits_slab"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    bits = args.mode.startswith("bits")
    if bits:
        d = np.load(os.path.join(args.root, "data", "bp", f"{args.data}_ref.npz")); x = d["train8"]
    else:
        d = np.load(os.path.join(args.root, "data", "k", f"{args.data}_K16.npz")); x = d["train_x"]
    H = x.shape[1]; G = 8 if bits else 16
    tr = torch.from_numpy(x).to(dev)                       # uint8 (N,H,W)
    proc = Tensor3DProcess(args.mode, device=dev, H=H, G=G)
    model = SmallUNet3D(proc.in_ch, proc.out_ch).to(dev)
    print(f"[t3d-{args.data}-{args.mode}] N={tr.shape[0]} H={H} G={G} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(model, 0.999)
    shifts = torch.arange(G, device=dev)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, tr.shape[0], (args.batch,), device=dev)
        xb = tr[ix]
        xb = ((xb.long()[..., None] >> shifts) & 1).float() if bits else xb.long()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            loss = proc.loss(model, xb)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update(model)
        losses.append(float(loss.item()))
        if step % 2000 == 0:
            print(f"[t3d-{args.data}-{args.mode}] step {step} loss {np.mean(losses[-1000:]):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "data": args.data, "mode": args.mode, "H": H, "G": G},
               os.path.join(args.root, "ckpt", f"t3d_{args.data}_{args.mode}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_t3d_{args.data}_{args.mode}.csv"),
               np.asarray(losses), delimiter=",")
    print(f"[t3d-{args.data}-{args.mode}] done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
