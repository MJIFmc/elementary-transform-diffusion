"""为 MNIST / CIFAR 灰度构建 K 级量化数据（K=2..256）。

MNIST：12 000 类均衡子集（seed 20261207），28×28，原始灰度 → K 级。
CIFAR-10：灰度 32×32，每类 1 200（共 12 000）→ K 级。
输出：data/k/{mnist,cifar}_K{K}.npz  （train_x/val_x: uint8 0..K-1, K）
"""
import gzip, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "k")

def parse_idx(p):
    with gzip.open(p, "rb") as f:
        d = f.read()
    ndim = d[3]
    dims = [int.from_bytes(d[4 + 4*i:8 + 4*i], "big") for i in range(ndim)]
    return np.frombuffer(d, np.uint8, offset=4 + 4*ndim).reshape(dims)

def mnist_subset():
    X = parse_idx(os.path.join(ROOT, "data", "train-images-idx3-ubyte.gz"))
    y = parse_idx(os.path.join(ROOT, "data", "train-labels-idx1-ubyte.gz"))
    rng = np.random.default_rng(20261207)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 1200, replace=False) for c in range(10)])
    rng.shuffle(idx)
    return X[idx], y[idx]

def cifar_subset():
    d = np.load(os.path.join(ROOT, "data", "cifar10_gray32.npz"))
    X, y = d["train_x"], d["train_y"]
    rng = np.random.default_rng(20261207)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 1200, replace=False) for c in range(10)])
    rng.shuffle(idx)
    return X[idx], y[idx]

def quantize(X, K):
    return np.round(X.astype(np.float32) / 255.0 * (K - 1)).astype(np.uint8)

def main():
    os.makedirs(OUT, exist_ok=True)
    for name, loader in [("mnist", mnist_subset), ("cifar", cifar_subset)]:
        X, y = loader()
        n = len(X)
        ntr = int(0.875 * n)
        for K in [2, 4, 8, 16, 32, 64, 128, 256]:
            Q = quantize(X, K)
            np.savez_compressed(os.path.join(OUT, f"{name}_K{K}.npz"),
                                train_x=Q[:ntr], train_y=y[:ntr], val_x=Q[ntr:], val_y=y[ntr:], K=K)
            print(f"{name} K={K}: {Q.shape}, levels={len(np.unique(Q))}, mean={Q.mean()/(K-1):.3f}")

if __name__ == "__main__":
    main()
