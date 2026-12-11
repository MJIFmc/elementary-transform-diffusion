"""冒烟测试：tiny 设置下跑通 损失前向/反向/采样 管线，不训练。"""
import numpy as np
import torch
from model import SmallUNet
from processes import build_process
from common import get_device, set_seed

def main():
    dev = get_device()
    set_seed(0)
    x0 = (torch.rand(8, 1, 28, 28, device=dev) < 0.13).float()
    for scheme in ["gauss", "mask", "elem", "elem_small", "rowA", "rowB", "rowC"]:
        proc = build_process(scheme, dev)
        if scheme.startswith("elem"):
            proc.T = 10                     # 冒烟测试缩小
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        if scheme in ("rowB", "rowC"):
            r_np = np.array([int(np.linalg.matrix_rank(a[0])) for a in x0.cpu().numpy()])
            r_t = torch.from_numpy(r_np).long().to(dev)
            loss = proc.loss(model, x0, r_t)
        else:
            loss = proc.loss(model, x0)
        loss.backward()
        if scheme == "gauss":
            s = proc.sample(model, 4, steps=5)
        elif scheme == "mask":
            s = proc.sample(model, 4, steps=5)
        else:
            s = proc.sample(model, 4)
        assert s.shape == (4, 1, 28, 28) and s.min() >= 0 and s.max() <= 1, s.shape
        assert np.isfinite(loss.item())
        print(f"[smoke] {scheme:10s} loss={loss.item():.4f} 参数={n_params/1e6:.2f}M "
              f"采样 min={s.min():.0f} max={s.max():.0f} ✓", flush=True)
    print("冒烟测试全部通过")

if __name__ == "__main__":
    main()
