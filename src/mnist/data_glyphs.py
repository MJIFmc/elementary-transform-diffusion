"""受控二值字形数据集：用开源字体渲染文字，控制「种类数」与「笔画复杂度」。

数据集（28×28 二值，2000 样本级）：
  digits10      : 0-9 数字，1 字体                    （10 类，低复杂度）
  letters52     : 52 拉丁字母（大小写），1 字体         （52 类，中低复杂度）
  cjk100        : 100 个 CJK 字（按墨量中位数附近）     （100 类，中等复杂度）
  cjk100_simple : 100 个低墨量 CJK 字                  （100 类，简单）
  cjk100_complex: 100 个高墨量 CJK 字                  （100 类，复杂）

墨量（ink density）作为笔画复杂度的可量化代理：渲染后 1 像素占比。
每个字形渲染 20 次（随机位置/缩放抖动），保证同类内有变异。

用法：python data_glyphs.py
输出：data/glyphs/{name}.npz  （train_x, test_x, labels, glyphs, ink）
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = os.environ.get("GLYPH_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")  # HarmonyOS Sans SC used in the paper
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "glyphs")

def render(ch, rng, size=28, jitter=True):
    S = 112
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, int(S * 0.70))
    bbox = d.textbbox((0, 0), ch, font=f)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w <= 0 or h <= 0:
        return None
    f2 = ImageFont.truetype(FONT, int(f.size * (0.70 * S / max(w, h))))
    bbox = d.textbbox((0, 0), ch, font=f2)
    x = (S - (bbox[2] - bbox[0])) / 2 - bbox[0]
    y = (S - (bbox[3] - bbox[1])) / 2 - bbox[1]
    if jitter:
        x += rng.uniform(-0.03, 0.03) * S
        y += rng.uniform(-0.03, 0.03) * S
    d.text((x, y), ch, font=f2, fill=255)
    small = img.resize((size, size), Image.LANCZOS)
    a = (np.asarray(small) > 127).astype(np.uint8)
    ink = float(a.mean())
    if ink < 0.01 or ink > 0.60:
        return None
    return a, ink

def candidates(rng, n_cand=3000):
    """CJK 候选：常用区段抽样，过滤渲染失败。"""
    chars, inks = [], []
    while len(chars) < n_cand:
        cp = int(rng.integers(0x4E00, 0x9FA5))
        ch = chr(cp)
        r = render(ch, rng, jitter=False)
        if r is None:
            continue
        chars.append(ch); inks.append(r[1])
    return chars, np.array(inks)

def build(chars, ink_map, n_renders, rng, name):
    xs, ys, gs = [], [], []
    for gi, ch in enumerate(chars):
        for _ in range(n_renders):
            r = render(ch, rng)
            if r is None:
                continue
            xs.append(r[0]); ys.append(gi); gs.append(ch)
    X = np.stack(xs); Y = np.array(ys)
    idx = rng.permutation(len(X))
    ntr = int(0.85 * len(X))
    tr, te = idx[:ntr], idx[ntr:]
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"),
                        train_x=X[tr], train_y=Y[tr], test_x=X[te], test_y=Y[te],
                        glyphs=np.array(chars, dtype=object) if False else np.array("".join(chars)),
                        ink=np.array([ink_map[c] for c in chars]))
    print(f"{name}: {X.shape}, classes {len(chars)}, ink mean {np.mean([ink_map[c] for c in chars]):.3f}")

def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(20261212)
    # 数字与拉丁
    digits = list("0123456789")
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    ink_d = {c: render(c, rng, jitter=False)[1] for c in digits}
    ink_l = {c: render(c, rng, jitter=False)[1] for c in letters}
    build(digits, ink_d, 200, rng, "digits10")
    build(letters, ink_l, 40, rng, "letters52")
    # CJK：按墨量分位取简单/中位/复杂
    chars, inks = candidates(rng)
    order = np.argsort(inks)
    k = 100
    simple = [chars[i] for i in order[:k]]
    mid = [chars[i] for i in order[len(order)//2 - k//2: len(order)//2 + k//2]]
    complex_ = [chars[i] for i in order[-k:]]
    ink_all = {c: i for c, i in zip(chars, inks)}
    build(simple, ink_all, 20, rng, "cjk100_simple")
    build(mid, ink_all, 20, rng, "cjk100")
    build(complex_, ink_all, 20, rng, "cjk100_complex")
    # 统计
    for name in ["digits10", "letters52", "cjk100_simple", "cjk100", "cjk100_complex"]:
        d = np.load(os.path.join(OUT, f"{name}.npz"))
        print(f"  {name}: train {d['train_x'].shape}, density {d['train_x'].mean():.3f}, "
              f"ink range [{d['ink'].min():.2f},{d['ink'].max():.2f}]")

if __name__ == "__main__":
    main()
