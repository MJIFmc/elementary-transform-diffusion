"""训练：python train.py --scheme gauss|mask|elem|elem_small"""
import argparse, os, time
import numpy as np
import torch
from data import load_mnist, binarize, balanced_idx
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", required=True,
                    choices=["gauss", "mask", "elem", "elem_small", "rowA", "rowB", "rowC"])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per_class", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    dev = get_device()
    set_seed(args.seed)
    Xtr, ytr, _, _ = load_mnist(os.path.join(args.root, "data"))
    idx = balanced_idx(ytr, args.per_class, args.seed)
    x = torch.from_numpy(binarize(Xtr[idx])).unsqueeze(1).to(dev)   # (N,1,28,28) ∈{0,1}
    train_ranks = None
    if args.scheme in ("rowB", "rowC"):
        train_ranks = np.array([int(np.linalg.matrix_rank(a[0].cpu().numpy())) for a in x])
    proc = build_process(args.scheme, dev, train_ranks=train_ranks)
    ranks_t = torch.from_numpy(train_ranks).long().to(dev) if train_ranks is not None else None
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.scheme}] 参数 {nparam:.2f}M | device {dev} | 训练集 {x.shape[0]}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(model, 0.999)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, x.shape[0], (args.batch,), device=dev)
        x0 = x[ix]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            if ranks_t is not None:
                loss = proc.loss(model, x0, ranks_t[ix])
            else:
                loss = proc.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        losses.append(float(loss.item()))
        if step % 500 == 0 or step == 1:
            print(f"[{args.scheme}] step {step:6d}  loss(500均) {np.mean(losses[-500:]):.5f}  {time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.join(args.root, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.root, "runs"), exist_ok=True)
    torch.save({"ema": ema.state_dict(), "scheme": args.scheme,
                "cfg": {"in_ch": proc.in_ch, "out_ch": proc.out_ch}},
               os.path.join(args.root, "ckpt", f"{args.scheme}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_{args.scheme}.csv"), np.array(losses), delimiter=",")
    # 训练完成：EMA 权重采样 8×8 网格
    model.load_state_dict(ema.state_dict())
    samples = proc.sample(model, 64)
    grid = samples.reshape(8, 8, 28, 28).permute(0, 2, 1, 3).reshape(8 * 28, 8 * 28)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(os.path.join(args.root, "runs", f"val_{args.scheme}.png"),
                   1 - grid.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    except Exception as e:
        print("网格图跳过:", e)
    print(f"[{args.scheme}] 完成，用时 {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
