"""位平面分解：CIFAR-10 灰度 → 4 个二值平面（LSB..MSB）或 4 个 2-bit 四值平面。

bit k 平面: b_k = (v >> k) & 1，v 为 8-bit 灰度。
重建: v4 = Σ b_k 2^k（16 级）；quad 平面: q_k = (v >> (2k)) & 3，v8 = Σ q_k 4^k（256 级）。

输出：data/bp/cifar_bin_p{k}.npz、data/bp/cifar_quad_p{k}.npz、data/bp/cifar_ref.npz（真值 4bit/8bit）
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "bp")

def load(name):
    if name == "mnist":
        from data_k import mnist_subset
        return mnist_subset()
    d = np.load(os.path.join(ROOT, "data", "cifar10_gray32.npz"))
    X, y = d["train_x"], d["train_y"]
    rng = np.random.default_rng(20261207)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 1200, replace=False) for c in range(10)])
    rng.shuffle(idx)
    return X[idx], y[idx]

def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="cifar", choices=["cifar", "mnist"])
    name = ap.parse_args().data
    os.makedirs(OUT, exist_ok=True)
    X, y = load(name)
    ntr = int(0.875 * len(X))
    tr, va = X[:ntr], X[ntr:]
    # 8 个二值平面：bit k = (v >> k) & 1（k=7 为 MSB）
    for k in range(8):
        np.savez_compressed(os.path.join(OUT, f"{name}_bin_p{k}.npz"),
                            train_x=((tr >> k) & 1).astype(np.uint8), val_x=((va >> k) & 1).astype(np.uint8),
                            train_y=y[:ntr], val_y=y[ntr:])
        print(f"{name} bin plane {k}: density {((tr >> k) & 1).mean():.3f}")
    # 4 个三值平面：灰度先重采样到 0..80，再取 3 进制各位（k=3 为最高位）
    v81 = np.round(X.astype(np.float32) / 255.0 * 80).astype(np.int32)
    for k in range(4):
        t = ((v81 // (3 ** k)) % 3).astype(np.uint8)
        np.savez_compressed(os.path.join(OUT, f"{name}_tern_p{k}.npz"),
                            train_x=t[:ntr], val_x=t[ntr:], train_y=y[:ntr], val_y=y[ntr:])
        print(f"{name} tern plane {k}: mean {t.mean():.3f}")
    np.savez_compressed(os.path.join(OUT, f"{name}_ref.npz"),
                        train_x=(tr >> 4).astype(np.uint8), val_x=(va >> 4).astype(np.uint8),  # 16 级
                        train81=v81[:ntr].astype(np.uint8), val81=v81[ntr:].astype(np.uint8),   # 81 级
                        train8=tr, val8=va, train_y=y[:ntr], val_y=y[ntr:])

if __name__ == "__main__":
    main()
