"""模型：小型 UNet（≈1.5M 参数），四方案共用同一骨干，仅输入/输出通道数不同。"""
import math
import torch
import torch.nn as nn

class TimeEmb(nn.Module):
    def __init__(self, dim=64, out=128):
        super().__init__()
        self.dim, self.mlp = dim, nn.Sequential(nn.Linear(dim, out), nn.SiLU(), nn.Linear(out, out))
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), dim // 2))
        self.register_buffer("freqs", freqs)
    def forward(self, t):                       # t: (B,) ∈ [0,1]
        ang = t[:, None] * self.freqs[None, :]  # (B, dim/2)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb)

class ResBlock(nn.Module):
    def __init__(self, ch, tch):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.temb = nn.Linear(tch, ch)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.SiLU()
    def forward(self, x, temb):
        h = self.c1(self.act(self.n1(x)))
        h = h + self.temb(self.act(temb))[:, :, None, None]
        h = self.c2(self.act(self.n2(h)))
        return x + h

class SmallUNet(nn.Module):
    """3 级 UNet：28→14→7→14→28；通道 32/64/128；无 attention。"""
    def __init__(self, in_ch=1, out_ch=1, base=32, temb_dim=128):
        super().__init__()
        c = [base, base * 2, base * 4]
        self.temb = TimeEmb(64, temb_dim)
        self.inc = nn.Conv2d(in_ch, c[0], 3, padding=1)
        self.d1 = nn.ModuleList([ResBlock(c[0], temb_dim) for _ in range(2)])
        self.down1 = nn.Conv2d(c[0], c[1], 3, stride=2, padding=1)
        self.d2 = nn.ModuleList([ResBlock(c[1], temb_dim) for _ in range(2)])
        self.down2 = nn.Conv2d(c[1], c[2], 3, stride=2, padding=1)
        self.mid = nn.ModuleList([ResBlock(c[2], temb_dim) for _ in range(2)])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 4, stride=2, padding=1)
        self.u2 = nn.ModuleList([ResBlock(c[1] * 2, temb_dim) for _ in range(2)])
        self.up1 = nn.ConvTranspose2d(c[1] * 2, c[0], 4, stride=2, padding=1)
        self.u1 = nn.ModuleList([ResBlock(c[0] * 2, temb_dim) for _ in range(2)])
        self.out = nn.Sequential(nn.GroupNorm(8, c[0] * 2), nn.SiLU(),
                                 nn.Conv2d(c[0] * 2, out_ch, 3, padding=1))
    def forward(self, x, t):
        temb = self.temb(t)
        h = self.inc(x)
        for b in self.d1: h = b(h, temb)
        s1 = h
        h = self.down1(h)
        for b in self.d2: h = b(h, temb)
        s2 = h
        h = self.down2(h)
        for b in self.mid: h = b(h, temb)
        h = self.up2(h)
        h = torch.cat([h, s2], 1)
        for b in self.u2: h = b(h, temb)
        h = self.up1(h)
        h = torch.cat([h, s1], 1)
        for b in self.u1: h = b(h, temb)
        return self.out(h)

if __name__ == "__main__":
    m = SmallUNet()
    n = sum(p.numel() for p in m.parameters())
    print(f"参数量: {n/1e6:.2f}M")
    x = torch.randn(2, 1, 28, 28); t = torch.rand(2)
    print("输出:", m(x, t).shape, "| mask 版:", SmallUNet(3, 3)(torch.randn(2, 3, 28, 28), t).shape)
