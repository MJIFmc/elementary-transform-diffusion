"""训练灰度 MNIST 行吸收扩散：python train_gray.py --steps 12000"""
import argparse, os, time
import numpy as np
import torch
from data import load_mnist, balanced_idx
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per_class", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--scheme", default="grayA", choices=["grayA", "grayA256"])
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    Xtr, ytr, _, _ = load_mnist(os.path.join(args.root, "data"))
    idx = balanced_idx(ytr, args.per_class, args.seed)
    # 保留 uint8 灰度，线性缩放至 [0,1]，不阈值化
    x = torch.from_numpy(Xtr[idx].astype(np.float32) / 255.0).unsqueeze(1).to(dev)
    proc = build_process(args.scheme, dev, H=28)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[mnist-{args.scheme}] 参数 {nparam:.2f}M | device {dev} | N={x.shape[0]} | "
          f"mean={x.mean().item():.4f} std={x.std().item():.4f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    ema = EMA(model, 0.999)
    losses, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, x.shape[0], (args.batch,), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            loss = proc.loss(model, x[ix])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update(model)
        losses.append(float(loss.item()))
        if step % 500 == 0 or step == 1:
            print(f"[mnist-{args.scheme}] step {step:6d} loss(500均) {np.mean(losses[-500:]):.5f} {time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.join(args.root, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(args.root, "runs"), exist_ok=True)
    torch.save({"ema": ema.state_dict(), "scheme": f"mnist-{args.scheme}", "cfg": {"in_ch": proc.in_ch, "out_ch": proc.out_ch}},
               os.path.join(args.root, "ckpt", f"mnist_{args.scheme}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_mnist_{args.scheme}.csv"), np.asarray(losses), delimiter=",")
    model.load_state_dict(ema.state_dict())
    samples = proc.sample(model, 64)
    grid = samples.reshape(8, 8, 28, 28).permute(0, 2, 1, 3).reshape(224, 224)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(os.path.join(args.root, "runs", f"val_mnist_{args.scheme}.png"), grid.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    print(f"[mnist-{args.scheme}] 完成，用时 {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
