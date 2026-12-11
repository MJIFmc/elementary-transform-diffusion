"""共享：设备/种子/EMA/cosine 调度。"""
import math, random
import numpy as np
import torch

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.others = {k: v for k, v in model.state_dict().items()
                       if not v.dtype.is_floating_point}
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
    def state_dict(self):
        d = {k: v.clone() for k, v in self.shadow.items()}
        d.update({k: v.clone() for k, v in self.others.items()})
        return d

def cosine_alpha_bar(T, device="cpu", offset=0.008, min_ab=1e-5, max_ab=0.9999):
    """Nichol & Dhariwal 的 cosine ᾱ_t，t=0..T（t=0 表示未加噪）。"""
    i = torch.arange(T + 1, device=device, dtype=torch.float64)
    f = torch.cos(math.pi / 2 * (i / T + offset) / (1 + offset)) ** 2
    ab = f / f[0]
    return ab.clamp(min_ab, max_ab).float()
