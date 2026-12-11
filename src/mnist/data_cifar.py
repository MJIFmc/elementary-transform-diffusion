"""CIFAR-10 / BSDS500 数据加载与灰度化工具。

CIFAR-10 python 版（kriz tar.gz）：pickle 批次文件，每条 (10000,3,32,32) uint8 行主序 RGB。
BSDS500：BSRsdsimages.tgz 解出 images/{train,test,val}/*.jpg。
灰度：ITU-R BT.601 luma = 0.299R + 0.587G + 0.114B。
输出：uint8 (N,H,W) npz，训练时再 /255。
"""
import pickle, gzip, os, glob
import numpy as np
from PIL import Image

def load_cifar10_gray(tar_path, out_npz, size=32):
    """解包 CIFAR-10 python tar，转灰度并保存 (train 50000, test 10000)。"""
    import tarfile, tempfile
    if os.path.exists(out_npz):
        d = np.load(out_npz)
        return d["train_x"], d["train_y"], d["test_x"], d["test_y"]
    out_dir = os.path.join(os.path.dirname(out_npz), "cifar_extract")
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(out_dir)
    base = os.path.join(out_dir, "cifar-10-batches-py")

    def load_batch(fn):
        with open(fn, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        data = d["data"].reshape(-1, 3, 32, 32)          # (N,3,32,32) RGB
        labels = np.array(d["labels"], dtype=np.int64)
        rgb = data.transpose(0, 2, 3, 1).astype(np.float32)
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        return np.rint(gray).clip(0, 255).astype(np.uint8), labels

    tr_x, tr_y = [], []
    for i in range(1, 6):
        x, y = load_batch(os.path.join(base, f"data_batch_{i}"))
        tr_x.append(x); tr_y.append(y)
    tr_x = np.concatenate(tr_x); tr_y = np.concatenate(tr_y)
    te_x, te_y = load_batch(os.path.join(base, "test_batch"))
    np.savez_compressed(out_npz, train_x=tr_x, train_y=tr_y, test_x=te_x, test_y=te_y)
    return tr_x, tr_y, te_x, te_y

def load_bsds_gray(tar_path, out_npz, size=32):
    """BSDS500 jpg → 灰度 resize 到 size×size。返回 (img uint8 (N,H,W), split array)。"""
    if os.path.exists(out_npz):
        d = np.load(out_npz)
        return d["images"], d["split"]
    import tarfile, tempfile
    out_dir = os.path.join(os.path.dirname(out_npz), "bsds_extract")
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(out_dir)
    hits = glob.glob(os.path.join(out_dir, "**", "images"), recursive=True)
    base = hits[0] if hits else out_dir
    xs, sp = [], []
    for split in ("train", "val", "test"):
        for fn in sorted(glob.glob(os.path.join(base, split, "*.jpg"))):
            im = Image.open(fn).convert("L").resize((size, size), Image.LANCZOS)
            xs.append(np.asarray(im, dtype=np.uint8))
            sp.append(split)
    xs = np.stack(xs)
    np.savez_compressed(out_npz, images=xs, split=np.array(sp))
    return xs, np.array(sp)

def rank_stats(imgs, tols=(1e-1, 1e-2, 1e-3, 1e-6), sample=300, seed=0):
    """不同相对奇异值阈值下的实域秩统计 + 有效秩（谱熵）。imgs: (N,H,W) float [0,1]。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(imgs), min(sample, len(imgs)), replace=False)
    out = {f"rank@{t:g}": [] for t in tols}
    eff = []
    for i in idx:
        sv = np.linalg.svd(imgs[i], compute_uv=False)
        for t in tols:
            out[f"rank@{t:g}"].append(int((sv > t * sv[0]).sum()))
        p = sv / (sv.sum() + 1e-12)
        p = p[p > 1e-12]
        eff.append(float(np.exp(-(p * np.log(p)).sum())))
    stats = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": int(min(v)), "max": int(max(v))}
             for k, v in out.items()}
    stats["effective_rank"] = {"mean": float(np.mean(eff)), "std": float(np.std(eff))}
    return stats

if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tgz = "$DATA_DIR/cifar-10-python.tar.gz"
    if os.path.exists(tgz):
        tr_x, tr_y, te_x, te_y = load_cifar10_gray(tgz, os.path.join(here, "data", "cifar10_gray32.npz"))
        print("CIFAR gray:", tr_x.shape, te_x.shape, "mean", tr_x.mean())
        print("rank stats (train, /255):", np.dumps if False else rank_stats(tr_x.astype(np.float32) / 255))
    tgz2 = "$DATA_DIR/BSRsdsimages.tgz"
    if os.path.exists(tgz2):
        im, sp = load_bsds_gray(tgz2, os.path.join(here, "data", "bsds_gray32.npz"), size=32)
        print("BSDS gray:", im.shape, "splits", {s: int((sp == s).sum()) for s in set(sp)})
        print("rank stats:", rank_stats(im.astype(np.float32) / 255))
