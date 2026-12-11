"""DIV2K valid 100 张风景照 → 32×32 灰度 npz；记忆测试评估。

用法：
  python div2k.py prep      # 解压+灰度+32×32，保存 data/div2k_gray32.npz
  python eval_div2k.py      # 另见 eval_div2k.py
"""
import zipfile, os, glob
import numpy as np
from PIL import Image

def prep(zip_path, out_npz, size=32, train_frac=0.8, seed=0):
    out_dir = "$DATA_DIR/div2k_extract"
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    pngs = sorted(glob.glob(os.path.join(out_dir, "**", "*.png"), recursive=True))
    assert len(pngs) >= 100, f"解出 {len(pngs)} 张"
    xs = []
    for p in pngs[:100]:
        im = Image.open(p).convert("L")
        w, h = im.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)
        xs.append(np.asarray(im, dtype=np.uint8))
    xs = np.stack(xs)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(xs))
    ntr = int(train_frac * len(xs))
    tr, te = xs[idx[:ntr]], xs[idx[ntr:]]
    np.savez_compressed(out_npz, train_x=tr, test_x=te)
    print(f"DIV2K: {len(xs)} 张 → train {tr.shape} test {te.shape} → {out_npz}")
    return tr, te

if __name__ == "__main__":
    import sys
    p = prep("$DATA_DIR/DIV2K_valid_HR.zip",
             "mnist-exp/data/div2k_gray32.npz")
    print("mean", p[0].mean(), "std", p[0].std())
