"""K 值字形训练：python train_glyphs_k.py --name digits10 --K 4 --steps 8000"""
import argparse, os, time
import numpy as np
import torch
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(args.root, "data", "glyphs_k", f"{args.name}_K{args.K}.npz"), allow_pickle=True)
    tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
    proc = LevelCategoricalProcess(device=dev, H=28, K=args.K)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    print(f"[glyphK-{args.name}-K{args.K}] N={tr.shape[0]} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(model, 0.999)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, tr.shape[0], (args.batch,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            loss = proc.loss(model, tr[ix])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update(model)
        losses.append(float(loss.item()))
        if step % 1000 == 0:
            print(f"[glyphK-{args.name}-K{args.K}] step {step} loss {np.mean(losses[-1000:]):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "name": args.name, "K": args.K},
               os.path.join(args.root, "ckpt", f"glyphK_{args.name}_K{args.K}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_glyphK_{args.name}_K{args.K}.csv"), np.asarray(losses), delimiter=",")
    print(f"[glyphK-{args.name}-K{args.K}] done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
