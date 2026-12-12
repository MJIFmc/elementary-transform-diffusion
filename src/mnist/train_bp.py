"""位平面训练：python train_bp.py --kind bin --p 3 --steps 8000"""
import argparse, os, time
import numpy as np
import torch
from model import SmallUNet
from processes import RowAbsorbProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["bin", "quad", "tern"])
    ap.add_argument("--data", default="cifar", choices=["cifar", "mnist"])
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(args.root, "data", "bp", f"{args.data}_{args.kind}_p{args.p}.npz"))
    H = d["train_x"].shape[1]
    tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
    if args.kind == "bin":
        proc = RowAbsorbProcess("rowA", device=dev, H=H)   # 输出 1 通道 sigmoid
    else:
        from processes import LevelCategoricalProcess
        proc = LevelCategoricalProcess(device=dev, H=H, K=(4 if args.kind == "quad" else 3))
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    print(f"[bp-{args.kind}-p{args.p}] N={tr.shape[0]} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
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
        if step % 2000 == 0:
            print(f"[bp-{args.kind}-p{args.p}] step {step} loss {np.mean(losses[-1000:]):.4f} {time.time()-t0:.0f}s", flush=True)
    tag = f"{args.kind}_p{args.p}" if args.data == "cifar" else f"{args.data}_{args.kind}_p{args.p}"
    torch.save({"ema": ema.state_dict(), "kind": args.kind, "p": args.p, "data": args.data},
               os.path.join(args.root, "ckpt", f"bp_{tag}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_bp_{tag}.csv"), np.asarray(losses), delimiter=",")
    print(f"[bp-{args.kind}-p{args.p}] done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
