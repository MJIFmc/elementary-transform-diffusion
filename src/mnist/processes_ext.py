"""二维扩展过程：成熟方案基线 + 按位条件链。

GaussianGrayProcess      —— 连续灰度 DDPM（cosine ᾱ，ε 预测，DDIM），成熟方案对照；
PixelMaskCategoricalProcess —— 逐像素掩码 + K 类头（掩码扩散的灰度版对照）；
ChainPlaneProcess        —— 按位条件链：上下文=更高位平面（已知），生成当前平面。
"""
import torch
import torch.nn.functional as F
from common import cosine_alpha_bar
from processes3d import Tensor3DProcess

class GaussianGrayProcess:
    in_ch = out_ch = 1
    def __init__(self, T=1000, device="cuda", H=32):
        self.T, self.device, self.H = T, device, H
        self.alpha_bar = cosine_alpha_bar(T, device)
    def q_sample(self, x0, t_int):
        ab = self.alpha_bar[t_int].view(-1, 1, 1, 1)
        eps = torch.randn_like(x0)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, eps
    def loss(self, model, x0):
        t_int = torch.randint(1, self.T + 1, (x0.shape[0],), device=self.device)
        xt, eps = self.q_sample(x0, t_int)
        return F.mse_loss(model(xt, t_int.float() / self.T), eps)
    @torch.no_grad()
    def sample(self, model, n, steps=50, chunk=250):
        model.eval(); out = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x = torch.randn(m, 1, self.H, self.H, device=self.device)
            tau = torch.linspace(self.T, 1, steps + 1, device=self.device).long()
            for i in range(steps):
                t_cur, t_prev = tau[i], tau[i + 1]
                tt = torch.full((m,), t_cur.item() / self.T, device=self.device)
                eps = model(x, tt)
                ab_c, ab_p = self.alpha_bar[t_cur], self.alpha_bar[t_prev]
                x0 = (x - (1 - ab_c).sqrt() * eps) / ab_c.sqrt()
                x = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * eps      # DDIM, η=0
            out.append(x.clamp(0, 1))
        return torch.cat(out)                                        # (n,1,H,H) ∈ [0,1] 连续

class PixelMaskCategoricalProcess:
    """逐像素吸收 + K 类 softmax 头；每步提交剩余掩码像素的随机子集。"""
    in_ch = 2
    def __init__(self, device="cuda", H=32, K=16, T=None):
        self.device, self.H, self.K = device, H, K
        self.out_ch = K
        self.T = T or H
    def _input(self, content, mask):
        return torch.cat([content / (self.K - 1.0), mask[:, None].float()], dim=1)
    def loss(self, model, x0):
        B, _, H, W = x0.shape
        t = torch.randint(1, self.T + 1, (B,), device=x0.device)
        mask = torch.rand(B, H, W, device=x0.device) < (t.float() / self.T)[:, None, None]
        content = x0 * (~mask[:, None]).float()
        logits = model(self._input(content, mask), t.float() / self.T)          # (B,K,H,W)
        tgt = x0[:, 0].round().long().clamp(0, self.K - 1)
        ce = F.cross_entropy(logits, tgt, reduction="none")
        w = mask.float()
        return (ce * w).sum() / w.sum().clamp_min(1.0)
    @torch.no_grad()
    def sample(self, model, n, chunk=250):
        model.eval(); H, K, T = self.H, self.K, self.T; outs = []
        for s0 in range(0, n, chunk):
            b = min(chunk, n - s0)
            content = torch.zeros(b, 1, H, H, device=self.device)
            mask = torch.ones(b, H, H, dtype=torch.bool, device=self.device)
            for step in range(T):
                tt = torch.full((b,), (T - step) / float(T), device=self.device)
                logits = model(self._input(content, mask), tt)
                p = torch.softmax(logits.permute(0, 2, 3, 1), -1).reshape(-1, K)
                lvl = torch.multinomial(p, 1).reshape(b, H, H)
                samp = lvl.float()[:, None] / (K - 1.0)
                remain = mask.sum(dim=(1, 2))
                k = torch.ceil(remain.float() / (T - step)).long().clamp_min(1)
                commit = Tensor3DProcess._choose(mask, k)
                content = torch.where(commit[:, None], samp, content)
                mask = mask & (~commit)
            outs.append((content * (K - 1)).round())
        return torch.cat(outs)                                                  # (n,1,H,H) 灰度级

class ChainPlaneProcess:
    """按位条件链：上下文 = 更高位平面（全部已知），逐行生成当前平面。"""
    def __init__(self, device="cuda", H=32, n_ctx=1):
        self.device, self.H, self.n_ctx = device, H, n_ctx
        self.in_ch, self.out_ch = 2 + n_ctx, 1
        self.T = H
    def _input(self, content, mask_rows, ctx):
        B, _, H, W = content.shape
        m = mask_rows.view(B, 1, H, 1).expand(B, 1, H, W).float()
        return torch.cat([content, m] + [c.view(B, 1, H, W).float() for c in ctx], dim=1)
    def loss(self, model, x0, ctx):
        B, _, H, W = x0.shape
        t = torch.randint(1, H + 1, (B,), device=x0.device)
        order = torch.rand(B, H, device=x0.device).argsort(dim=1)
        mask = order.argsort(dim=1) < t[:, None]
        content = x0 * (~mask[:, None, :, None]).float()
        logits = model(self._input(content, mask, ctx), t.float() / H)
        bce = F.binary_cross_entropy_with_logits(logits, x0, reduction="none")
        w = mask[:, None, :, None].expand_as(bce).float()
        return (bce * w).sum() / w.sum().clamp_min(1.0)
    @torch.no_grad()
    def sample(self, model, ctx, chunk=250):
        n = ctx[0].shape[0]; H = self.H; outs = []
        for s0 in range(0, n, chunk):
            b = min(chunk, n - s0)
            c = [x[s0:s0 + b] for x in ctx]
            content = torch.zeros(b, 1, H, H, device=self.device)
            order = torch.rand(b, H, device=self.device).argsort(dim=1)
            filled = torch.zeros(b, H, dtype=torch.bool, device=self.device)
            bidx = torch.arange(b, device=self.device)
            for step in range(H):
                row = order[:, step]
                tt = torch.full((b,), (H - step) / float(H), device=self.device)
                logits = model(self._input(content, ~filled, c), tt)
                content[bidx, 0, row, :] = torch.bernoulli(torch.sigmoid(logits[bidx, 0, row, :]))
                filled[bidx, row] = True
            outs.append(content)
        return torch.cat(outs)                                                  # (n,1,H,H) ∈ {0,1}


class PixelMaskOneHotProcess(PixelMaskCategoricalProcess):
    """受控对照：与 PixelMaskCategoricalProcess 完全相同的掩码与采样，只把内容编码从
    标量（level/(K-1)）换成 one-hot —— 用来验证"未填"与"灰度 0"不可区分是否导致密度塌缩。"""
    def __init__(self, device="cuda", H=32, K=16, T=None):
        super().__init__(device, H, K, T)
        self.in_ch = 1 + K
    def _input(self, content, mask):
        lvl = content[:, 0].round().long().clamp(0, self.K - 1)
        oh = F.one_hot(lvl, self.K).float().permute(0, 3, 1, 2) * (~mask)[:, None].float()
        return torch.cat([oh, mask[:, None].float()], dim=1)
