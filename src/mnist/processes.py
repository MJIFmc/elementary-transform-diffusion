"""三种前向过程 + 各自的反向采样器。这是实验的核心对照。

约定：模型输入 t 一律归一化到 [0,1]。
S1 gauss    ：x_t = √ᾱ_t x0 + √(1-ᾱ_t) ε，预测 ε，DDIM 采样。
S2 mask     ：逐像素 {0,1,MASK}，cosine mask 调度，mask 位置 CE，ancestral 采样。
S3 elem     ：随机初等行变换（RMS 归一化空间），预测归一化 x0，反向线性混合。
  - elem      ：shear=1.0（打乱档）
  - elem_small：shear=0.05（微步档）
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from common import cosine_alpha_bar

MASK_TOKEN = 2.0

# ---------------------------------------------------------------- S1
class GaussianProcess:
    name = "gauss"
    in_ch = out_ch = 1
    def __init__(self, T=1000, device="cuda"):
        self.T, self.device = T, device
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
        model.eval()
        out = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x = torch.randn(m, 1, 28, 28, device=self.device)
            tau = torch.linspace(self.T, 1, steps + 1, device=self.device).long()
            for i in range(steps):
                t_cur, t_prev = tau[i], tau[i + 1]
                tt = torch.full((m,), t_cur.item() / self.T, device=self.device)
                eps = model(x, tt)
                ab_c, ab_p = self.alpha_bar[t_cur], self.alpha_bar[t_prev]
                x0 = (x - (1 - ab_c).sqrt() * eps) / ab_c.sqrt()
                x = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * eps   # DDIM, η=0
            out.append(x.clamp(0, 1).round().clamp(0, 1))
        return torch.cat(out)   # (n,1,28,28) ∈ {0,1}

# ---------------------------------------------------------------- S2
class MaskProcess:
    name = "mask"
    in_ch = out_ch = 3
    def __init__(self, T=1000, device="cuda"):
        self.T, self.device = T, device
        i = torch.arange(T + 1, device=device, dtype=torch.float64)
        self.gamma = (1 - torch.cos(math.pi / 2 * i / T)).float()   # 0→1
    def _onehot(self, x):                       # (B,1,H,W) 值{0,1,2} → (B,3,H,W)
        return F.one_hot(x.squeeze(1).long(), 3).permute(0, 3, 1, 2).float()
    def loss(self, model, x0):
        t = torch.randint(1, self.T + 1, (x0.shape[0],), device=self.device)
        g = self.gamma[t].view(-1, 1, 1, 1)
        xt = torch.where(torch.rand_like(x0) < g, torch.full_like(x0, MASK_TOKEN), x0)
        logits = model(self._onehot(xt), t.float() / self.T)          # (B,3,H,W)
        masked = (xt == MASK_TOKEN).squeeze(1)                        # (B,H,W)
        if masked.sum() == 0:
            return logits.sum() * 0.0
        # 目标必须是原始值 x0（被 mask 位置的答案），而不是 xt——
        # 若用 xt，MASK 位置的目标是「MASK 类」，模型学成恒等映射（v1 的 bug，CE→0 即红旗）
        ce = F.cross_entropy(logits, x0.long().squeeze(1), reduction="none")
        return ce.masked_select(masked).mean()
    @torch.no_grad()
    def sample(self, model, n, steps=50, chunk=250):
        model.eval()
        out = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x = torch.full((m, 1, 28, 28), MASK_TOKEN, device=self.device)
            tau = torch.linspace(self.T, 1, steps + 1, device=self.device).long()
            for i in range(steps):
                t_cur, t_next = tau[i], tau[i + 1]
                tt = torch.full((m,), t_cur.item() / self.T, device=self.device)
                probs = torch.softmax(model(self._onehot(x), tt), dim=1)  # (B,3,H,W)
                draw = torch.multinomial(probs.permute(0, 2, 3, 1).reshape(-1, 3), 1)
                draw = draw.reshape(m, 28, 28).float()
                m_now = (x == MASK_TOKEN).squeeze(1)
                # 本轮把 MASK 比例从 γ(t_cur) 降到 γ(t_next)：揭示比例 = (γ_c-γ_n)/γ_c
                # 对 U(0,1) 随机序，阈值 1-keep_frac 即可在 masked 位置精确按比例揭示
                g_c, g_n = self.gamma[t_cur].item(), self.gamma[t_next].item()
                keep_frac = min(1.0, (g_c - g_n) / max(g_c, 1e-6))
                reveal = m_now & (torch.rand(m, 28, 28, device=self.device) >= 1.0 - keep_frac)
                if i == steps - 1:
                    reveal = m_now                       # 最后一步全部揭示
                x = torch.where(reveal.unsqueeze(1), draw.unsqueeze(1), x)
            out.append((x == 1).float())
        return torch.cat(out)

# ---------------------------------------------------------------- S3
class ElementaryProcess:
    out_ch = 1
    def __init__(self, T=100, shear=1.0, device="cuda", scheme_name="elem"):
        self.T, self.shear, self.device, self.name = T, shear, device, scheme_name
        self.in_ch = 1
    def normalize(self, x):                     # RMS → 1（等价于实验1的 Frobenius 归一化）
        rms = x.flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-8)
        return x / rms.view(-1, 1, 1, 1)
    @torch.no_grad()
    def _apply_ops(self, x, steps):
        """对每个样本独立施加 steps 次随机初等行变换（batch 向量化）。x:(B,1,H,W)"""
        B, _, H, W = x.shape
        dev = x.device
        for _ in range(steps):
            i = torch.randint(0, H, (B,), device=dev)
            j = (torch.randint(1, H, (B,), device=dev) + i) % H   # 保证 j≠i
            u = torch.rand(B, device=dev)
            c_sh = torch.randn(B, device=dev) * self.shear
            sign = (torch.randint(0, 2, (B,), device=dev) * 2 - 1).float()
            c_sc = sign * torch.empty(B, device=dev).uniform_(0.5, 1.5)
            swap = u < 0.2
            scale = (~swap) & (u < 0.4)
            shear = ~(swap | scale)
            ri = x[:, 0, i, :]
            rj = x[:, 0, j, :].clone()
            new_j = torch.where(shear[:, None], rj + c_sh[:, None] * ri, rj)
            new_i = torch.where(scale[:, None], c_sc[:, None] * ri, ri)
            a = torch.where(swap[:, None], new_j, new_i)   # 写入行 i
            b = torch.where(swap[:, None], ri, new_j)      # 写入行 j
            x[:, 0, i, :] = a
            x[:, 0, j, :] = b
            x = self.normalize(x)
        return x
    def loss(self, model, x0):
        B, _, H, W = x0.shape
        dev = x0.device
        t = torch.randint(1, self.T + 1, (B,), device=dev)
        x0n = self.normalize(x0)
        xt = x0n.clone()
        max_t = int(t.max().item())
        for k in range(1, max_t + 1):
            active = (t >= k).view(B, 1)          # bool (B,1)，与 (B,W) 对齐广播
            i = torch.randint(0, H, (B,), device=dev)
            j = (torch.randint(1, H, (B,), device=dev) + i) % H
            u = torch.rand(B, device=dev)
            c_sh = torch.randn(B, device=dev) * self.shear
            sign = (torch.randint(0, 2, (B,), device=dev) * 2 - 1).float()
            c_sc = sign * torch.empty(B, device=dev).uniform_(0.5, 1.5)
            swap = u < 0.2
            scale = (~swap) & (u < 0.4)
            shear = ~(swap | scale)
            ri = xt[:, 0, i, :]
            rj = xt[:, 0, j, :].clone()
            new_j = torch.where(shear[:, None], rj + c_sh[:, None] * ri, rj)
            new_i = torch.where(scale[:, None], c_sc[:, None] * ri, ri)
            a = torch.where(swap[:, None], new_j, new_i)
            b = torch.where(swap[:, None], ri, new_j)
            xt[:, 0, i, :] = torch.where(active, a, xt[:, 0, i, :])
            xt[:, 0, j, :] = torch.where(active, b, xt[:, 0, j, :])
            xt = self.normalize(xt)
        pred = model(xt, t.float() / self.T)
        return F.mse_loss(pred, x0n)
    @torch.no_grad()
    def sample(self, model, n, chunk=250):
        """反向：x_{t-1} = RMS((1-α_t) x_t + α_t â_0)，α_t = 1/(T-t+1)；起点 N(0,1)。"""
        model.eval()
        out = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x = torch.randn(m, 1, 28, 28, device=self.device)
            for t in range(self.T, 0, -1):
                tt = torch.full((m,), t / self.T, device=self.device)
                a0 = model(x, tt)
                alpha = 1.0 / (self.T - t + 1)
                x = self.normalize((1 - alpha) * x + alpha * a0)
            # 终判读：归一化空间中「墨水」电平 ≈ 1/√密度；阈值取各样本 |â_0| 的中位数（自适应）
            tau = torch.quantile(a0.abs().flatten(1), 0.5, dim=1, keepdim=True)
            bin_ = (a0.abs().flatten(1) > tau).float().view(m, 1, 28, 28)
            out.append(bin_)
        return torch.cat(out)

def build_process(scheme, device, train_ranks=None, H=28):
    if scheme == "gauss":
        return GaussianProcess(T=1000, device=device)
    if scheme == "mask":
        return MaskProcess(T=1000, device=device)
    if scheme == "elem":
        return ElementaryProcess(T=100, shear=1.0, device=device, scheme_name="elem")
    if scheme == "elem_small":
        return ElementaryProcess(T=100, shear=0.05, device=device, scheme_name="elem_small")
    if scheme in ("rowA", "rowB", "rowC"):
        return RowAbsorbProcess(scheme, device=device, train_ranks=train_ranks)
    if scheme == "grayA":
        return GrayRowAbsorbProcess(device=device, H=H)
    if scheme == "grayA256":
        return GrayCategoricalProcess(device=device, H=H)
    raise ValueError(scheme)

# ---------------------------------------------------------------- S5 行吸收扩散（乘零方案 A/B/C）
_CANVAS_CACHE = {}

def _canvas_table(device):
    """[I_r 0;0 0]，r=0..28 → (29,28,28)。"""
    if device not in _CANVAS_CACHE:
        tabs = np.zeros((29, 28, 28), dtype=np.float32)
        for r in range(29):
            for i in range(r):
                tabs[r, i, i] = 1.0
        _CANVAS_CACHE[device] = torch.from_numpy(tabs).to(device)
    return _CANVAS_CACHE[device]

class GrayRowAbsorbProcess:
    """灰度版 S5-A：零矩阵吸收态，随机行序，一行一行预测连续亮度。
    H 可配置（MNIST 28 / CIFAR 32）；软目标 BCE 在被遮盖行上。"""
    name = "grayA"
    in_ch = 2
    out_ch = 1
    def __init__(self, device="cuda", H=28):
        self.device = device
        self.H = H
        self.T = H
    def _input(self, content, mask_rows):
        B, _, H, W = content.shape
        mask = mask_rows.view(B, 1, H, 1).expand(B, 1, H, W).float()
        return torch.cat([content, mask], dim=1)
    def loss(self, model, x0):
        B, _, H, W = x0.shape
        t = torch.randint(1, H + 1, (B,), device=x0.device)
        order = torch.rand(B, H, device=x0.device).argsort(dim=1)
        # 每个样本随机选择恰好 t_i 个未观测行
        ranks = order.argsort(dim=1)
        mask = ranks < t[:, None]
        xt = x0 * (~mask[:, None, :, None]).float()
        logits = model(self._input(xt, mask), t.float() / H)
        bce = F.binary_cross_entropy_with_logits(logits.float(), x0.float(), reduction="none")
        weight = mask[:, None, :, None].expand_as(bce).float()
        return (bce * weight).sum() / weight.sum().clamp_min(1.0)
    @torch.no_grad()
    def sample(self, model, n, chunk=250, return_trajectory=False):
        model.eval()
        outputs, trajectories = [], []
        H = self.H
        for start in range(0, n, chunk):
            b = min(chunk, n - start)
            content = torch.zeros(b, 1, H, H, device=self.device)
            order = torch.rand(b, H, device=self.device).argsort(dim=1)
            filled = torch.zeros(b, H, dtype=torch.bool, device=self.device)
            bidx = torch.arange(b, device=self.device)
            snap_steps = set(np.linspace(0, H - 1, 6).round().astype(int).tolist())
            for step in range(H):
                row = order[:, step]
                remaining = H - step
                tt = torch.full((b,), remaining / float(H), device=self.device)
                pred = torch.sigmoid(model(self._input(content, ~filled), tt).float())
                content = content.clone()
                # 预测均值；不额外加噪，保留灰度像素强度
                content[bidx, 0, row, :] = pred[bidx, 0, row, :]
                filled[bidx, row] = True
                if return_trajectory and start == 0 and b == 1 and step in snap_steps:
                    trajectories.append((f"填充行 {step+1}/{H}", content[0, 0].cpu().numpy().copy()))
            outputs.append(content.clamp(0, 1))
        out = torch.cat(outputs)
        return (out, trajectories) if return_trajectory else out

class GrayCategoricalProcess:
    """灰度行吸收（256 类离散输出）：与二值 S5-A 同构——每像素 256 类分布，采样时按类别抽样。
    这是「连续均值坍缩」的关键对照：若它在自然灰度图上同样坍缩，则问题在行吸收方案本身；
    若它能出结构，则问题在连续均值输出。"""
    name = "grayA256"
    in_ch = 2
    out_ch = 256
    def __init__(self, device="cuda", H=28):
        self.device = device
        self.H = H
        self.T = H
    def _input(self, content, mask_rows):
        B, _, H, W = content.shape
        mask = mask_rows.view(B, 1, H, 1).expand(B, 1, H, W).float()
        return torch.cat([content, mask], dim=1)
    def loss(self, model, x0):
        B, _, H, W = x0.shape
        t = torch.randint(1, H + 1, (B,), device=x0.device)
        order = torch.rand(B, H, device=x0.device).argsort(dim=1)
        ranks = order.argsort(dim=1)
        mask = ranks < t[:, None]
        xt = x0 * (~mask[:, None, :, None]).float()
        logits = model(self._input(xt, mask), t.float() / H)      # (B,256,H,W)
        tgt = (x0[:, 0] * 255.0).round().long().clamp(0, 255)     # (B,H,W)
        ce = F.cross_entropy(logits, tgt, reduction="none")       # (B,H,W)
        w = mask.view(B, H, 1).expand(B, H, W).float()
        return (ce * w).sum() / w.sum().clamp_min(1.0)
    @torch.no_grad()
    def sample(self, model, n, chunk=100, return_trajectory=False):
        model.eval()
        outputs, traj = [], []
        H = self.H
        for start in range(0, n, chunk):
            b = min(chunk, n - start)
            content = torch.zeros(b, 1, H, H, device=self.device)
            order = torch.rand(b, H, device=self.device).argsort(dim=1)
            filled = torch.zeros(b, H, dtype=torch.bool, device=self.device)
            bidx = torch.arange(b, device=self.device)
            snap = set(np.linspace(0, H - 1, 6).round().astype(int).tolist())
            for step in range(H):
                row = order[:, step]
                tt = torch.full((b,), (H - step) / float(H), device=self.device)
                logits = model(self._input(content, ~filled), tt)   # (b,256,H,W)
                # 只为当前行逐像素采样类别
                row_logits = logits[bidx, :, row, :].permute(0, 2, 1)   # (b,W,256)
                samp = torch.multinomial(
                    torch.softmax(row_logits.reshape(-1, 256), dim=-1), 1).reshape(b, 1, H)  # (b,1,W)
                content = content.clone()
                content[bidx, 0, row, :] = samp[:, 0, :].float() / 255.0
                filled[bidx, row] = True
                if return_trajectory and start == 0 and b == 1 and step in snap:
                    traj.append((f"填充行 {step+1}/{H}", content[0, 0].cpu().numpy().copy()))
            outputs.append(content.clamp(0, 1))
        out = torch.cat(outputs)
        return (out, traj) if return_trajectory else out

class LevelCategoricalProcess:
    """K 值灰度行吸收（K=2,3,4,8,...）：像素取值 0..K-1，按 K 类分布采样。
    用于检验「二值 vs 锐度」：K 增大即每像素熵增大，输出仍是离散采样（锐利）。"""
    in_ch = 2
    def __init__(self, device="cuda", H=28, K=4):
        self.device = device
        self.H = H
        self.K = K
        self.out_ch = K
        self.T = H
    def _input(self, content, mask_rows):
        B, _, H, W = content.shape
        mask = mask_rows.view(B, 1, H, 1).expand(B, 1, H, W).float()
        return torch.cat([content, mask], dim=1)
    def loss(self, model, x0):
        B, _, H, W = x0.shape
        K = self.K
        t = torch.randint(1, H + 1, (B,), device=x0.device)
        order = torch.rand(B, H, device=x0.device).argsort(dim=1)
        ranks = order.argsort(dim=1)
        mask = ranks < t[:, None]
        xt = x0 * (~mask[:, None, :, None]).float()
        logits = model(self._input(xt / (K - 1.0), mask), t.float() / H)   # (B,K,H,W)
        tgt = x0[:, 0].round().long().clamp(0, K - 1)
        ce = F.cross_entropy(logits, tgt, reduction="none")               # (B,H,W)
        w = mask.view(B, H, 1).expand(B, H, W).float()
        return (ce * w).sum() / w.sum().clamp_min(1.0)
    @torch.no_grad()
    def sample(self, model, n, chunk=250, return_trajectory=False):
        model.eval()
        K, H = self.K, self.H
        out_imgs, traj = [], []
        for start in range(0, n, chunk):
            b = min(chunk, n - start)
            content = torch.zeros(b, 1, H, H, device=self.device)
            order = torch.rand(b, H, device=self.device).argsort(dim=1)
            filled = torch.zeros(b, H, dtype=torch.bool, device=self.device)
            bidx = torch.arange(b, device=self.device)
            for step in range(H):
                row = order[:, step]
                tt = torch.full((b,), (H - step) / float(H), device=self.device)
                logits = model(self._input(content, ~filled), tt)
                row_logits = logits[bidx, :, row, :].permute(0, 2, 1)      # (b,W,K)
                samp = torch.multinomial(torch.softmax(row_logits.reshape(-1, K), -1), 1)
                content = content.clone()
                content[bidx, 0, row, :] = samp.reshape(b, -1).float() / (K - 1.0)
                filled[bidx, row] = True
                if return_trajectory and start == 0 and b == 1:
                    traj.append((step, content[0, 0].cpu().numpy().copy()))
            out_imgs.append((content.clamp(0, 1) * (K - 1)).round())
        out = torch.cat(out_imgs)
        return (out, traj) if return_trajectory else out

class RowAbsorbProcess:
    """行粒度吸收扩散（允许乘零 → 唯一吸收态=零矩阵）。
    rowA：画布=全黑，无秩条件，任意序填充；
    rowB：画布=[I_r 0;0 0]（r~训练集秩分布），秩条件通道（常数 r/28），任意序填充；
    rowC：同 rowB，但训练与采样均按固定行序（前向替换序=采样填充序=0→27），
          采样前先爬标准式阶梯 0→I_1→…→I_r（确定性，不查模型）。
    训练目标：被替换（零化/画布化）行上的 BCE(logits, x0)。
    """
    out_ch = 1
    needs_ranks = False          # 子类实例里按 mode 设定
    def __init__(self, scheme, device="cuda", train_ranks=None, H=28):
        self.scheme = scheme
        self.mode = scheme[-1]
        self.device = device
        self.H = H
        self.T = H
        self.in_ch = 2 if self.mode == "A" else 3
        self.needs_ranks = self.mode != "A"
        self.train_ranks = train_ranks
        self.canvas_tab = _canvas_table(device)
        self.rng = np.random.default_rng(20261209)
    def _sample_r(self, m):
        if self.train_ranks is None:
            return torch.randint(1, 21, (m,), device=self.device)
        idx = self.rng.integers(0, len(self.train_ranks), m)
        return torch.from_numpy(self.train_ranks[idx]).long().to(self.device)
    def _build_input(self, content, mask_rows, r):
        """content (B,1,28,28)；mask_rows (B,28) bool（True=画布行/未填行）；r (B,) long 或 None"""
        B, _, H, W = content.shape
        mask_2d = mask_rows.view(B, 1, H, 1).expand(B, 1, H, W).float()
        chs = [content, mask_2d]
        if self.mode != "A":
            chs.append((r.float() / float(self.H)).view(B, 1, 1, 1).expand(B, 1, H, W))
        return torch.cat(chs, dim=1)
    def loss(self, model, x0, ranks=None):
        B, _, Hm, Wm = x0.shape
        t = torch.randint(1, self.T + 1, (B,), device=self.device)
        if self.mode == "C":
            mask_rows = torch.arange(self.T, device=self.device)[None, :] < t[:, None]
        else:
            mask_rows = torch.rand(B, self.T, device=self.device).argsort(dim=1) < t[:, None]
        if self.mode == "A":
            canvas_rows = torch.zeros(B, Hm, Wm, device=self.device)
            r = None
        else:
            r = ranks if ranks is not None else self._sample_r(B)
            canvas_rows = self.canvas_tab[r]
        inp = self._build_input(
            torch.where(mask_rows[:, :, None], canvas_rows, x0.squeeze(1)).unsqueeze(1),
            mask_rows, r)
        logits = model(inp, t.float() / self.T)
        bce = F.binary_cross_entropy_with_logits(logits, x0, reduction="none")
        w = mask_rows.view(B, 1, Hm, 1).expand_as(bce).float()
        return (bce * w).sum() / w.sum().clamp_min(1.0)
    def _fill(self, model, content, r, m, traj=None):
        filled = torch.zeros(m, self.H, dtype=torch.bool, device=self.device)
        if self.mode == "C":
            # loss 遮盖 0..t-1，揭示顺序必须是 27,26,...,0，使剩余未填行始终为 0..t-1
            fill_order = torch.arange(self.H - 1, -1, -1, device=self.device).unsqueeze(0).expand(m, self.H)
        else:
            fill_order = torch.rand(m, self.H, device=self.device).argsort(dim=1)
        b_idx = torch.arange(m, device=self.device)
        for s in range(self.T):
            row = fill_order[:, s]
            t_cur = self.T - s                  # 剩余未填行数：28 → 1
            tt = torch.full((m,), t_cur / self.T, device=self.device)
            inp = self._build_input(content, ~filled, r)
            probs = torch.sigmoid(model(inp, tt).squeeze(1))        # (m,28,28)
            sampled = torch.bernoulli(probs)                        # (m,28,28)
            content = content.clone()
            content[b_idx, 0, row, :] = sampled[b_idx, row, :]
            filled[b_idx, row] = True
            if traj is not None and s in (3, 9, 17, 27):
                traj.append((f"填充 {s+1}/{self.H}", content[0, 0].detach().cpu().numpy()))
        return content
    @torch.no_grad()
    def sample(self, model, n, chunk=250, return_r=False):
        model.eval()
        imgs, rs = [], []
        for s0 in range(0, n, chunk):
            m = min(chunk, n - s0)
            traj = None
            if self.mode == "A":
                r = None
                content = torch.zeros(m, 1, self.H, self.H, device=self.device)
            else:
                r = self._sample_r(m)
                content = self.canvas_tab[r].unsqueeze(1).clone()
            if self.mode == "C":
                content = torch.zeros(m, 1, self.H, self.H, device=self.device)
                for k in range(1, self.H + 1):
                    grow = (r >= k)[:, None]
                    content[:, 0, k - 1, :] = torch.where(
                        grow, self.canvas_tab[r][:, k - 1, :], content[:, 0, k - 1, :])
            content = self._fill(model, content, r, m, traj)
            imgs.append(content.clamp(0, 1).round())
            if r is not None:
                rs.append(r)
        out = torch.cat(imgs)
        return (out, torch.cat(rs)) if return_r else out
    @torch.no_grad()
    def sample_trajectory(self, model, r):
        """单样本可视化轨迹（C 含阶梯段）。返回 [(标签, 28x28 ndarray)]"""
        model.eval()
        states = []
        m = 1
        r_t = torch.tensor([r], device=self.device)
        if self.mode == "A":
            content = torch.zeros(1, 1, 28, 28, device=self.device)
            states.append(("起点：全黑（秩0）", content[0, 0].cpu().numpy()))
        else:
            if self.mode == "C":
                content = torch.zeros(1, 1, 28, 28, device=self.device)
                for k in range(1, r + 1):
                    content[:, 0, k - 1, :] = self.canvas_tab[r_t][:, k - 1, :]
                    if k in (1, max(1, r // 2), r):
                        states.append((f"阶梯 I_{k}", content[0, 0].cpu().numpy()))
            else:
                content = self.canvas_tab[r_t].unsqueeze(1).clone()
            states.append((f"画布 [I_{r} 0;0 0]（秩{r}）", content[0, 0].cpu().numpy()))
        traj = [("填充中…", None)]
        content = self._fill(model, content, r_t, 1, traj)
        for lab, arr in traj[1:]:
            states.append((lab, arr))
        states.append(("终点图像", content[0, 0].cpu().numpy()))
        return states
