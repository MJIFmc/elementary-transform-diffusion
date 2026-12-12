"""K 级 MNIST/CIFAR 训练：python train_k.py --data mnist --K 16 --steps 8000"""
import argparse, os, time
import numpy as np
import torch
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["mnist", "cifar"])
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    d = np.load(os.path.join(args.root, "data", "k", f"{args.data}_K{args.K}.npz"))
    H = d["train_x"].shape[1]
    tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
    proc = LevelCategoricalProcess(device=dev, H=H, K=args.K)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    print(f"[K-{args.data}-{args.K}] N={tr.shape[0]} H={H} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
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
            print(f"[K-{args.data}-{args.K}] step {step} loss {np.mean(losses[-1000:]):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "data": args.data, "K": args.K},
               os.path.join(args.root, "ckpt", f"kn_{args.data}_K{args.K}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_kn_{args.data}_K{args.K}.csv"), np.asarray(losses), delimiter=",")
    print(f"[K-{args.data}-{args.K}] done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
