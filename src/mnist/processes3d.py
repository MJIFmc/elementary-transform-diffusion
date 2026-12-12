"""三维灰度张量 (H,W,灰度) 的吸收扩散。

编码：
  one-hot 模式  X[i,j,g]=1 ⟺ 像素灰度=g（每根纤维恰好一个 1，用 softmax 采样保证）；
  bits 模式    X[i,j,k]=灰度的第 k 位（逐元素 Bernoulli）。
吸收（"乘零"）：
  slab  —— 沿空间行零化整块 H×G 板（行吸收的三维版）；
  fiber —— 沿灰度轴零化整根纤维（等价于逐像素掩码，但表示在三维 one-hot/位张量上）。

采样：slab 逐行填充；fiber 每步提交剩余掩码纤维的随机子集（标准吸收扩散采样）。
"""
import torch
import torch.nn.functional as F

class Tensor3DProcess:
    def __init__(self, mode, device="cuda", H=32, G=16, T=None):
        assert mode in ("slab", "fiber", "level", "bits_slab", "bits_fiber"), mode
        self.mode, self.device, self.H, self.G = mode, device, H, G
        self.bits = mode.startswith("bits")
        self.in_ch, self.out_ch = 2, 1
        self.T = T or H

    # ---- 编码 / 解码 ----
    def encode(self, x):
        """x: (B,H,W) long 灰度级 → (B,1,H,W,G)；bits 模式下 x 已是 (B,H,W,G) float。"""
        if self.bits:
            return x.float().unsqueeze(1)
        return F.one_hot(x.long(), self.G).float().unsqueeze(1)

    def decode(self, content):
        """(B,1,H,W,G) → (B,H,W) 灰度 ∈ [0,1]"""
        c = content.squeeze(1)
        if self.bits:
            w = (2 ** torch.arange(self.G, device=c.device)).float()
            return (c * w).sum(-1) / (2 ** self.G - 1)
        return c.argmax(-1).float() / (self.G - 1)

    # ---- 前向掩码 ----
    def _mask(self, B, device):
        H = self.H
        if self.mode.endswith("slab"):
            t = torch.randint(1, H + 1, (B,), device=device)
            order = torch.rand(B, H, device=device).argsort(dim=1)
            ranks = order.argsort(dim=1)
            rows = ranks < t[:, None]                       # True = 被零化
            return rows[:, :, None].expand(B, H, H).contiguous(), t
        t = torch.randint(1, self.T + 1, (B,), device=device)
        u = torch.rand(B, H, H, device=device)
        return u < (t.float() / self.T)[:, None, None], t

    def _input(self, content, mask):
        m = mask[:, None, :, :, None].float().expand_as(content)
        return torch.cat([content * (1 - m), m], dim=1)

    # ---- 训练 ----
    def loss(self, model, x0):
        if self.mode == "level":
            return self.loss_level(model, x0)
        B = x0.shape[0]
        content = self.encode(x0)                            # (B,1,H,W,G)
        mask, t = self._mask(B, x0.device)                   # (B,H,W) bool
        logits = model(self._input(content, mask), t.float() / self.T).squeeze(1)
        if self.bits:
            bce = F.binary_cross_entropy_with_logits(logits, content.squeeze(1), reduction="none")
            w = mask[..., None].expand_as(bce).float()
            return (bce * w).sum() / w.sum().clamp_min(1.0)
        return F.cross_entropy(logits[mask], x0.long()[mask])

    # ---- 采样 ----
    def _draw(self, logits):
        """logits (B,H,W,G) → 采样结果（one-hot 或 bits），形状 (B,H,W,G)"""
        if self.bits:
            return torch.bernoulli(torch.sigmoid(logits))
        p = torch.softmax(logits, dim=-1).reshape(-1, self.G)
        lvl = torch.multinomial(p, 1).reshape(logits.shape[:-1])
        return F.one_hot(lvl, self.G).float()

    @staticmethod
    def _choose(mask, k):
        """每个样本从 mask=True 的位置里随机选 k 个。"""
        r = torch.where(mask, torch.rand_like(mask.float()), torch.full_like(mask.float(), 2.0))
        rank = r.flatten(1).argsort(dim=1).argsort(dim=1)
        return ((rank < k[:, None]) & mask.flatten(1)).view_as(mask)

    @torch.no_grad()
    def sample(self, model, n, chunk=125):
        if self.mode == "level":
            return self.sample_level(model, n, chunk)
        model.eval()
        H, G = self.H, self.G
        outs = []
        for s0 in range(0, n, chunk):
            b = min(chunk, n - s0)
            content = torch.zeros(b, 1, H, H, G, device=self.device)
            if self.mode.endswith("slab"):
                order = torch.rand(b, H, device=self.device).argsort(dim=1)
                filled = torch.zeros(b, H, dtype=torch.bool, device=self.device)
                bidx = torch.arange(b, device=self.device)
                for step in range(H):
                    row = order[:, step]
                    tt = torch.full((b,), (H - step) / float(H), device=self.device)
                    mask = (~filled)[:, :, None].expand(b, H, H)
                    logits = model(self._input(content, mask), tt).squeeze(1)
                    content[bidx, 0, row, :, :] = self._draw(logits[bidx, row])
                    filled[bidx, row] = True
            else:
                mask = torch.ones(b, H, H, dtype=torch.bool, device=self.device)
                for step in range(self.T):
                    tt = torch.full((b,), (self.T - step) / float(self.T), device=self.device)
                    logits = model(self._input(content, mask), tt).squeeze(1)
                    samp = self._draw(logits).unsqueeze(1)
                    remain = mask.sum(dim=(1, 2))
                    k = torch.ceil(remain.float() / (self.T - step)).long().clamp_min(1)
                    commit = self._choose(mask, k)
                    content = torch.where(commit[:, None, :, :, None], samp, content)
                    mask = mask & (~commit)
            outs.append(self.decode(content))
        return torch.cat(outs)                                 # (n,H,W) ∈ [0,1]

    # ---- level 模式：沿灰度轴逐级"乘零"（三维特有） ----
    def loss_level(self, model, x0):
        """随机揭示次序；已揭示的灰度层保留，其余层整片置零；
        目标 = 下一层 g* 的像素掩码（对所有像素做 BCE）。"""
        B, H, W = x0.shape
        G = self.G
        order = torch.rand(B, G, device=x0.device).argsort(dim=1)      # 揭示次序
        t = torch.randint(1, G, (B,), device=x0.device)                # 已揭示层数 1..G-1
        revealed = order.argsort(dim=1) < t[:, None]                   # (B,G)
        content = F.one_hot(x0.long(), G).float() * revealed[:, None, None, :]
        nxt = order.gather(1, t[:, None]).squeeze(1)                   # (B,) 下一层
        y = (x0 == nxt[:, None, None]).float()                         # (B,H,W)
        inp = torch.cat([content.unsqueeze(1),
                         revealed[:, None, None, None, :].float().expand(B, 1, H, W, G)], dim=1)
        logits = model(inp, t.float() / G).squeeze(1).mean(-1)      # 沿灰度轴取均值 → 每像素一个 logit
        return F.binary_cross_entropy_with_logits(logits, y)

    @torch.no_grad()
    def sample_level(self, model, n, chunk=125, descending=True):
        """按固定次序逐层揭示；每层在未分配像素上 Bernoulli 采样，最后一层收尾。"""
        model.eval(); H, G = self.H, self.G; outs = []
        order = list(range(G - 1, -1, -1)) if descending else list(range(G))
        for s0 in range(0, n, chunk):
            b = min(chunk, n - s0)
            content = torch.zeros(b, 1, H, H, G, device=self.device)
            assigned = torch.zeros(b, H, H, dtype=torch.bool, device=self.device)
            for s, g in enumerate(order):
                revealed = torch.zeros(b, G, dtype=torch.bool, device=self.device)
                if s:
                    revealed[:, order[:s]] = True
                inp = torch.cat([content,
                                 revealed[:, None, None, None, :].float().expand(b, 1, H, H, G)], dim=1)
                tt = torch.full((b,), max(s, 1) / float(G), device=self.device)
                logits = model(inp, tt).squeeze(1).mean(-1)
                take = torch.bernoulli(torch.sigmoid(logits)).bool() & (~assigned)
                if s == G - 1:
                    take = ~assigned                                   # 收尾：剩余像素全部归最后一层
                content = content.clone()
                content[:, 0, :, :, g] = take.float()
                assigned = assigned | take
            outs.append(self.decode(content))
        return torch.cat(outs)
