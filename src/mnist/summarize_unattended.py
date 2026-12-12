"""汇总无人值守队列结果 → runs/unattended_summary.md

新实验：metrics_t3d_*.json（三维张量）、metrics_ext_*.json（DDPM 基线 / 逐像素掩码 / 按位条件链）
参照：metrics_kn_*_K16.json（二维行吸收 K=16）、metrics_bp*.json（位平面独立堆叠 BP4）
"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "runs")

def fmt(d, k, nd=3):
    v = d.get(k)
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"

def ratio(d):
    a, b = d.get("pair_mse"), d.get("real_pair_mse")
    return f"{a / b:.2f}×" if isinstance(a, float) and isinstance(b, float) and b > 0 else "—"

def table(rows):
    out = ["| 方案 | 密度 生/真 | 样本对 MSE 生/真 | 倍数 | 类别熵 | 置信 | 有效秩 生/真 | 记忆比 | CE/lnK |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in rows:
        out.append(f"| {name} | {fmt(d,'gen_density')}/{fmt(d,'real_density')} | "
                   f"{fmt(d,'pair_mse',4)}/{fmt(d,'real_pair_mse',4)} | {ratio(d)} | "
                   f"{fmt(d,'class_entropy_norm')} | {fmt(d,'conf')} | "
                   f"{fmt(d,'eff_rank',1)}/{fmt(d,'real_eff_rank',1)} | {fmt(d,'memorization_ratio')} | "
                   f"{fmt(d,'ce_over_lnK')} |")
    return out

def main():
    new, ref = [], []
    for f in sorted(glob.glob(os.path.join(R, "metrics_t3d_*.json"))) + \
             sorted(glob.glob(os.path.join(R, "metrics_ext_*.json"))):
        d = json.load(open(f))
        new.append((f"{d.get('data', '')} {d['name']}".strip(), d))
    for f in sorted(glob.glob(os.path.join(R, "metrics_kn_*_K16.json"))):
        d = json.load(open(f)); ref.append((f"{d['data']} 二维行吸收 K=16", d))
    for data, sfx in (("cifar", ""), ("mnist", "_mnist")):
        f = os.path.join(R, f"metrics_bp{sfx}.json")
        if os.path.exists(f):
            for v in json.load(open(f))["variants"]:
                if v["name"].startswith("BP4"):
                    ref.append((f"{data} 位平面独立堆叠 BP4", v))
    lines = ["# 无人值守队列结果汇总", "",
             "## 新实验（三维张量 / 条件链 / 成熟方案基线）", ""] + table(new) + ["",
             "## 参照（已有结果）", ""] + table(ref) + [""]
    p = os.path.join(R, "unattended_summary.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nsaved {p}")

if __name__ == "__main__":
    main()
