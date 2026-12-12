"""上下文漂移（exposure bias）测量：补全误差分解的第四项。

训练时模型的上下文是**真实行**，生成时是**模型自己生成的行**。
对同一批真实图像、同一随机次序，逐行比较：
  - 教师强制（teacher forcing）：上下文 = 真实行      → CE_tf
  - 自由运行（free running）  ：上下文 = 模型生成行  → CE_fr
两者之差 CE_fr − CE_tf 即上下文漂移带来的额外误差。

输出 runs/theory_exposure.json
"""
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from model import SmallUNet
from processes import LevelCategoricalProcess
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@torch.no_grad()
def exposure(model, proc, x0, dev):
    """x0: (B,1,H,W) 真实图像（取值 0..K-1）。返回 (CE_tf, CE_fr)。"""
    B, _, H, W = x0.shape
    K = proc.K
    order = torch.rand(B, H, device=dev).argsort(dim=1)
    gen = torch.zeros_like(x0)
    filled = torch.zeros(B, H, dtype=torch.bool, device=dev)
    bidx = torch.arange(B, device=dev)
    ce_tf = ce_fr = ent_tf = ent_fr = 0.0
    cnt = 0
    for step in range(H):
        row = order[:, step]
        mask = ~filled                       # 与生成时一致：所有未填行都被掩码
        tt = torch.full((B,), (H - step) / H, device=dev)
        ctx_tf = x0 * (~mask[:, None, :, None]).float()
        logits_tf = model(proc._input(ctx_tf / (K - 1.0), mask), tt)
        logits_fr = model(proc._input(gen / (K - 1.0), mask), tt)
        tgt = x0[bidx, 0, row, :].round().long().clamp(0, K - 1)
        ce_tf += float(F.cross_entropy(logits_tf[bidx, :, row, :], tgt, reduction="sum"))
        ce_fr += float(F.cross_entropy(logits_fr[bidx, :, row, :], tgt, reduction="sum"))
        lp_tf = torch.log_softmax(logits_tf[bidx, :, row, :], 1)
        lp_fr = torch.log_softmax(logits_fr[bidx, :, row, :], 1)
        ent_tf += float(-(lp_tf.exp() * lp_tf).sum())
        ent_fr += float(-(lp_fr.exp() * lp_fr).sum())
        cnt += B * W
        samp = torch.multinomial(
            torch.softmax(logits_fr[bidx, :, row, :].permute(0, 2, 1).reshape(-1, K), -1), 1).reshape(B, W)
        gen = gen.clone()
        gen[bidx, 0, row, :] = samp.float()
        filled[bidx, row] = True
    return ce_tf / cnt, ce_fr / cnt, ent_tf / cnt, ent_fr / cnt

def main():
    dev = get_device(); set_seed(7)
    rows = []
    for data, K in [("mnist", 2), ("mnist", 256), ("cifar", 2), ("cifar", 256)]:
        ck = os.path.join(ROOT, "ckpt", f"kn_{data}_K{K}.pt")
        if not os.path.exists(ck):
            continue
        d = np.load(os.path.join(ROOT, "data", "k", f"{data}_K{K}.npz"))
        tr = torch.from_numpy(d["train_x"].astype(np.float32)).unsqueeze(1).to(dev)
        H = tr.shape[2]
        proc = LevelCategoricalProcess(device=dev, H=H, K=K)
        model = SmallUNet(proc.in_ch, proc.out_ch).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev)["ema"]); model.eval()
        ix = torch.randint(0, tr.shape[0], (256,), device=dev)
        ce_tf, ce_fr, ent_tf, ent_fr = exposure(model, proc, tr[ix], dev)
        rows.append({"data": data, "K": K,
                     "ce_teacher_forced": ce_tf, "ce_free_running": ce_fr,
                     "ent_teacher_forced": ent_tf, "ent_free_running": ent_fr,
                     "entropy_drift": ent_fr - ent_tf,
                     "entropy_drift_rel": (ent_fr - ent_tf) / ent_tf})
        print(f"{data:6s} K={K:3d}  预测熵: 数据上下文={ent_tf:.4f}  生成上下文={ent_fr:.4f}  "
              f"漂移={ent_fr-ent_tf:+.4f} ({(ent_fr-ent_tf)/ent_tf*100:+.1f}%)  "
              f"[CE 对真实行: {ce_tf:.3f} → {ce_fr:.3f}]", flush=True)
        del model, tr
        torch.cuda.empty_cache()
    json.dump(rows, open(os.path.join(ROOT, "runs", "theory_exposure.json"), "w"), ensure_ascii=False, indent=2)
    print("saved runs/theory_exposure.json")

if __name__ == "__main__":
    main()
