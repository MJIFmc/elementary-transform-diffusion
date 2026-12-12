"""K 值灰度字形数据：同一批字形渲染后量化为 K 个灰度级（K=2,3,4,8,...）。

复用 data_glyphs.py 的字形集合与渲染逻辑，但不阈值化：
  112px 居中渲染 → LANCZOS 缩到 28×28 灰度 → 量化 q = round(v/255*(K-1))。
输出：data/glyphs_k/{name}_K{K}.npz  （train_x: uint8 0..K-1, K, ink）

用法：python data_glyphs_k.py
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = os.environ.get("GLYPH_FONT", "os.environ.get("GLYPH_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "glyphs_k")

def render_gray(ch, rng, size=28):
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
    x += rng.uniform(-0.03, 0.03) * S
    y += rng.uniform(-0.03, 0.03) * S
    d.text((x, y), ch, font=f2, fill=255)
    small = img.resize((size, size), Image.LANCZOS)
    return np.asarray(small, dtype=np.uint8)

def load_glyph_chars(name):
    """从已有的二值字形数据中取回字形字符列表。"""
    d = np.load(os.path.join(ROOT, "data", "glyphs", f"{name}.npz"), allow_pickle=True)
    s = str(d["glyphs"])
    return list(s)

def build(name, chars, K, n_renders, rng):
    xs, ys = [], []
    for gi, ch in enumerate(chars):
        for _ in range(n_renders):
            g = render_gray(ch, rng)
            if g is None:
                continue
            q = np.round(g.astype(np.float32) / 255.0 * (K - 1)).astype(np.uint8)
            xs.append(q); ys.append(gi)
    X = np.stack(xs); Y = np.array(ys)
    idx = rng.permutation(len(X))
    ntr = int(0.85 * len(X))
    tr, te = idx[:ntr], idx[ntr:]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}_K{K}.npz")
    np.savez_compressed(path, train_x=X[tr], train_y=Y[tr], test_x=X[te], test_y=Y[te],
                        K=K, glyphs="".join(chars), ink=np.array([float((x > 0).mean()) for x in X]))
    used = [len(np.unique(x)) for x in X[:50]]
    print(f"{name}_K{K}: {X.shape}, classes {len(chars)}, levels used ≈ {np.mean(used):.1f}, "
          f"mean {(X.mean() / (K - 1)):.3f}")

def main():
    rng = np.random.default_rng(20261213)
    specs = [("digits10", [2, 3, 4]), ("cjk100_complex", [2, 3, 4, 8])]
    for name, Ks in specs:
        chars = load_glyph_chars(name)
        for K in Ks:
            n_r = 200 if name == "digits10" else 20
            build(name, chars, K, n_r, rng)

if __name__ == "__main__":
    main()
