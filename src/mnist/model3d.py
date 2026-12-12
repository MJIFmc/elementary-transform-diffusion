"""三维 UNet：把灰度轴当作深度维，输入 (B,C,H,W,G)，只在 H/W 上降采样。

用于「三维灰度张量」实验：X[i,j,g] 为 one-hot（灰度级）或位平面（二值）。
"""
import torch
import torch.nn as nn
from model import TimeEmb

class ResBlock3D(nn.Module):
    def __init__(self, ch, tch):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1)
        self.temb = nn.Linear(tch, ch)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1)
        self.act = nn.SiLU()
    def forward(self, x, temb):
        h = self.c1(self.act(self.n1(x)))
        h = h + self.temb(self.act(temb))[:, :, None, None, None]
        h = self.c2(self.act(self.n2(h)))
        return x + h

class SmallUNet3D(nn.Module):
    """3 级 3D UNet：H,W 降采样两次，G（灰度轴）分辨率保持。"""
    def __init__(self, in_ch=2, out_ch=1, base=16, temb_dim=128):
        super().__init__()
        c = [base, base * 2, base * 4]
        self.temb = TimeEmb(64, temb_dim)
        self.inc = nn.Conv3d(in_ch, c[0], 3, padding=1)
        self.d1 = nn.ModuleList([ResBlock3D(c[0], temb_dim)])          # 最高分辨率只放 1 块（省算力）
        self.down1 = nn.Conv3d(c[0], c[1], 3, stride=(2, 2, 1), padding=1)
        self.d2 = nn.ModuleList([ResBlock3D(c[1], temb_dim) for _ in range(2)])
        self.down2 = nn.Conv3d(c[1], c[2], 3, stride=(2, 2, 1), padding=1)
        self.mid = nn.ModuleList([ResBlock3D(c[2], temb_dim) for _ in range(2)])
        self.up2 = nn.ConvTranspose3d(c[2], c[1], (4, 4, 1), stride=(2, 2, 1), padding=(1, 1, 0))
        self.u2 = nn.ModuleList([ResBlock3D(c[1] * 2, temb_dim) for _ in range(2)])
        self.up1 = nn.ConvTranspose3d(c[1] * 2, c[0], (4, 4, 1), stride=(2, 2, 1), padding=(1, 1, 0))
        self.u1 = nn.ModuleList([ResBlock3D(c[0] * 2, temb_dim)])
        self.out = nn.Sequential(nn.GroupNorm(8, c[0] * 2), nn.SiLU(),
                                 nn.Conv3d(c[0] * 2, out_ch, 3, padding=1))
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
    for H in (28, 32):
        m = SmallUNet3D(2, 1)
        x = torch.randn(2, 2, H, H, 16); t = torch.rand(2)
        print(f"H={H} 参数量 {sum(p.numel() for p in m.parameters())/1e6:.2f}M 输出 {tuple(m(x, t).shape)}")
