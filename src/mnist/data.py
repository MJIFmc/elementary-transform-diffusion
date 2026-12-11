"""数据：下载/解析 MNIST（idx 格式），类均衡子集，二值化。"""
import gzip, os, urllib.request
import numpy as np

URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

def _parse(path):
    with gzip.open(path, "rb") as f:
        d = f.read()
    ndim = d[3]
    dims = [int.from_bytes(d[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(d, np.uint8, offset=4 + 4 * ndim).reshape(dims)

def load_mnist(data_dir):
    for fn in FILES.values():
        p = os.path.join(data_dir, fn)
        if not os.path.exists(p):
            urllib.request.urlretrieve(URL + fn, p)
    Xtr = _parse(os.path.join(data_dir, FILES["train_images"]))
    ytr = _parse(os.path.join(data_dir, FILES["train_labels"]))
    Xte = _parse(os.path.join(data_dir, FILES["test_images"]))
    yte = _parse(os.path.join(data_dir, FILES["test_labels"]))
    return Xtr, ytr, Xte, yte

def balanced_idx(y, per_class=1200, seed=20261207):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False)
                          for c in range(10)])
    rng.shuffle(idx)
    return idx

def binarize(X):
    return (X > 127).astype(np.float32)
