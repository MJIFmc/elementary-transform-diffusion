"""CIFAR-10 灰度 32×32 行吸收扩散训练：python train_cifar_gray.py --steps 20000"""
import argparse, os, time
import numpy as np
import torch
from data_cifar import load_cifar10_gray
from model import SmallUNet
from processes import GrayRowAbsorbProcess
from common import set_seed, get_device, EMA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--npz", default=None, help="灰度 npz（默认 CIFAR-10）；DIV2K 用 data/div2k_gray32.npz")
    ap.add_argument("--scheme", default="grayA", choices=["grayA", "grayA256"])
    args = ap.parse_args()
    dev = get_device(); set_seed(args.seed)
    if args.npz:
        d = __import__("numpy").load(args.npz)
        tr_x = d["train_x"]; tr_y = d["train_y"] if "train_y" in d else __import__("numpy").zeros(len(tr_x))
    else:
        tar = "$DATA_DIR/cifar-10-python.tar.gz"
        tr_x, tr_y, _, _ = load_cifar10_gray(tar, os.path.join(args.root, "data", "cifar10_gray32.npz"), size=args.H)
    x = torch.from_numpy(tr_x.astype(np.float32) / 255.0).unsqueeze(1).to(dev)
    from processes import build_process
    proc = build_process(args.scheme, dev, H=args.H)
    model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
    print(f"[cifar-{args.scheme}] 参数 {sum(p.numel() for p in model.parameters())/1e6:.2f}M | H={args.H} | "
          f"N={x.shape[0]} | mean={x.mean().item():.4f} std={x.std().item():.4f}", flush=True)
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
            print(f"[cifar-{args.scheme}] step {step:6d} loss(500均) {np.mean(losses[-500:]):.5f} {time.time()-t0:.0f}s", flush=True)
    torch.save({"ema": ema.state_dict(), "scheme": f"cifar-{args.scheme}", "cfg": {"in_ch": proc.in_ch, "out_ch": proc.out_ch}},
               os.path.join(args.root, "ckpt", f"cifar_{args.scheme}.pt"))
    np.savetxt(os.path.join(args.root, "runs", f"loss_cifar_{args.scheme}.csv"), np.asarray(losses), delimiter=",")
    model.load_state_dict(ema.state_dict())
    samples = proc.sample(model, 64)
    grid = samples.reshape(8, 8, args.H, args.H).permute(0, 2, 1, 3).reshape(8 * args.H, 8 * args.H)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(os.path.join(args.root, "runs", f"val_cifar_{args.scheme}.png"), grid.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    print(f"[cifar-{args.scheme}] 完成，用时 {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
