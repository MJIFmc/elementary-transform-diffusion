# Elementary Transformations as Diffusion? — Notes and Experiments

**Hongming Chen** · School of Mathematical Sciences, South China Normal University · `MJIF@m.scnu.edu.cn`

*Preliminary feasibility study, 2026-12-07 → 2026-12-11; published as a snapshot. Not peer
reviewed, code is research-prototype quality. How the work was done, what AI did and did
not do, and where the claims stop are stated in
[§9 Authorship, timeline and AI involvement](#9-authorship-timeline-and-ai-involvement).*

Can the *elementary matrix transformations* of linear algebra be used as the forward
("noising") process of a diffusion-like generative model for images? This repository
contains the theory notes and the experiments we ran to answer that question, from a
first-principles analysis to binary/grayscale image generation on MNIST, CIFAR-10,
BSDS500 and DIV2K.

**Short answer:** invertible elementary transformations do *not* work (they preserve
the very invariants — rank, row space, spectrum — that a diffusion prior must destroy).
Allowing **multiplication by zero** (a non-invertible elementary operation) repairs the
scheme: the zero matrix becomes a unique absorbing state shared by all images, and the
resulting *row-absorption diffusion* works on binary MNIST. On grayscale and natural
images it fails in two characteristic ways — mean-image collapse or noise collapse —
and at small sample sizes it degenerates into memorizing a few training images.

## 1. Research question

A grayscale image is a matrix $A \in \mathbb{R}^{m\times n}$. Linear algebra says every
matrix can be carried to a standard form by elementary (row/column) operations, and
every standard form can be carried back. This looks like a diffusion model: a canonical
endpoint (like the all-mask state of a discrete diffusion) plus a step-by-step inverse.
We tested this analogy rigorously, and then the repaired version (zero multiplication).

## 2. Theory in one page

| Setting | Forward process | Endpoint / prior | Verdict |
|---|---|---|---|
| Invertible row ops $A \mapsto PA$ | rank and row space preserved | orbit of $A$ (data-dependent) | ✗ no data-independent prior; reverse is a bijection |
| Invertible row+col ops | rank preserved | $[I_r\,0;0\,0]$, $r$ = rank | ✗ 29 possible endpoints; prior leaks $H(\text{rank})$ bits |
| **Zero multiplication allowed** | rank decreases monotonically | **zero matrix (unique absorbing state)** | ✓ valid absorbing diffusion |
| Standard (Gaussian) diffusion | $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ | $\mathcal N(0,I)$ | ✓ baseline |

Key facts verified numerically (64×64 binary image, rank 23):

* Invertible row ops / orthogonal row ops: rank and row-space projector are invariant to
  machine precision ($\le 2\times10^{-15}$) after 5 000 steps; reconstruction from the
  recorded transformation is exact ($10^{-6}$).
* Blind linear recovery $R^2$ from the transformed image collapses within tens of steps;
  a deterministic elimination direction is *worse* than a random one (0.015 vs 0.363 at
  25 % of the operation budget).
* With zero multiplication, rank decreases monotonically to 0 and the zero matrix is the
  single absorbing state — this is what makes generation possible.

## 3. Experiments and results

All experiments use the same small UNet (1.94 M parameters, 3 levels, no attention),
AdamW 3e-4, EMA 0.999, bf16, one RTX 5070 Laptop GPU (8 GB). Training sets are balanced
subsets of MNIST (12 k or 50 k), the full CIFAR-10 training set (grayscale, 32×32),
BSDS500 (300 images) and DIV2K valid (80 images). Seeds are fixed.

### 3.1 Binary MNIST (28×28, 1 000 generated samples per scheme)

| Scheme | Forward process | Class entropy / ln 10 | Diversity (Hamming) | Verdict |
|---|---|---:|---:|---|
| S1 Gaussian DDPM | additive noise | 0.995 | 0.161 | ✓ digits |
| S2 mask diffusion | per-pixel absorbing | 0.971 | 0.173 | ✓ digits |
| S3a invertible elementary | random shears, s=1.0 | 0.298 | 0.055 | ✗ collapse |
| S3b invertible elementary | random shears, s=0.05 | 0.000 | 0.023 | ✗ single mean image |
| **S5-A row absorption** | zero rows, random order | **0.867** | **0.155** | ✓ digits |
| **S5-B** | diagonal canvas $[I_r\,0;0\,0]$, rank-conditioned | **0.904** | **0.153** | ✓ + rank control ρ=0.909 |
| **S5-C** | ladder + fixed order | **0.897** | **0.151** | ✓ + rank control ρ=0.917 |

Scale-up (50 k images × 24 k steps) gave **no measurable gain** (all deltas ≤ 0.02):
the bottleneck is the model/parameterisation, not the data or the step budget.

### 3.1b Controlled glyph sets (font-rendered text, 28×28 binary)

To rule out "too many image categories" as the explanation for MNIST's behaviour, we rendered
controlled binary glyphs from an open-source font (HarmonyOS Sans SC Medium), with ink density
(1-pixel fraction) as a quantifiable complexity proxy. Five sets, same S5-A process, 8 000 steps:

| Set | Classes | Ink | Real density | Gen density | Entropy / ln K | Diversity | Memo ratio | Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| digits10 | 10 | 0.12 | 0.127 | 0.126 | 0.921 | 0.118 | 0.051 | 11.0 |
| letters52 | 52 | 0.14 | 0.141 | 0.148 | 0.918 | 0.172 | 0.172 | 12.5 |
| cjk100_simple | 100 | 0.12 | 0.127 | 0.134 | 0.869 | 0.165 | 0.259 | 14.6 |
| cjk100 | 100 | 0.20 | 0.195 | 0.198 | 0.900 | 0.182 | 0.373 | 16.8 |
| cjk100_complex | 100 | 0.24 | 0.230 | 0.237 | 0.911 | 0.175 | 0.391 | 16.7 |

* Class count is **not** the limiting factor: 10 vs 100 classes gives essentially the same entropy
  (0.921 vs 0.900) with matching density.
* Generation survives the full complexity range (ink 0.12 → 0.24): entropy 0.87–0.92, density error ≤ 0.01.
* Higher complexity shifts the balance toward memorisation (memo ratio 0.05 → 0.39): with more strokes
  there are fewer novel valid combinations, so samples sit closer to training instances.
* MNIST (entropy 0.867, diversity 0.155) is in the same regime as the controlled digits — its
  behaviour is not an artefact of handwriting variety.

### 3.2 Grayscale images

| Data | Output head | Result | Entropy / ln 10 | Effective rank |
|---|---|---|---:|---:|
| MNIST gray 28×28 | continuous mean | ✗ stripes | 0.581 | 5.5 |
| MNIST gray 28×28 | 256-class categorical | ✓ digits (speckled) | 0.757 | 9.9 |
| CIFAR-10 gray 32×32 | continuous mean | ✗ mean image | 0.150 | 1.29 |
| CIFAR-10 gray 32×32 | 256-class categorical | ✗ statistics-matching noise | 0.225 | 13.8 |

Natural images are numerically full-rank (CIFAR gray: 31.93 / 32; MNIST: 15.01 / 28),
so rank is *not* the dividing line. The failure tracks the **per-pixel/per-row
conditional entropy**: binary data is sharply predictable (1 bit), grayscale is not.

### 3.2b K-level quantization: binary vs sharpness

Same glyph sets rendered as K-level grayscale (K = 2, 3, 4, 8), with a K-way categorical head
and sampling from the class distribution. All K ∈ {2,3,4,8} work (entropy 0.89–0.96, density
error ≤ 0.01). With the 256-level head, MNIST grayscale also works (entropy 0.757); CIFAR
grayscale produces statistics-matching noise (entropy 0.225, 868/1000 classified as "deer").

The ordering variable is the model's achievable **conditional sharpness**, CE/ln K:

| Experiment | K | CE / ln K | Result |
|---|---:|---:|---|
| glyph digits | 2–4 | 0.047–0.059 | ✅ recognizable |
| glyph complex CJK | 2–8 | 0.107–0.126 | ✅ recognizable |
| MNIST grayscale | 256 | ~0.153 | ✅ digits (speckled) |
| CIFAR grayscale | 256 | ~0.764 | ❌ statistics-matching noise |

**Correction (2026-12-13).** An earlier version of the categorical sampler reshaped `(B,K,W)`
directly, sampling from a scrambled distribution. After fixing it (permute before reshape) and
re-running, the MNIST 256-level result improved from "noise / too bright" (entropy 0.340) to
"speckled digits" (entropy 0.757), and CIFAR 256-level from "pure noise" to "statistics-matching
noise". The conclusion therefore changes: the scheme is **not** binary-specific; it works when
the per-row conditional distribution is sharp enough for the model (low CE/ln K).

### 3.2c K sweep on MNIST and CIFAR: where is the boundary?

K = 2, 4, …, 256, same 8 k-step budget, row absorption + K-way categorical sampling:

| Data | CE/ln K | class entropy (K=2 → 256) | density (gen vs real) | verdict |
|---|---:|---|---|---|
| MNIST (28×28) | 0.155–0.183 (flat) | 0.876 → 0.810 | 0.11–0.13 vs 0.131 | ✅ valid through K=256 |
| CIFAR-10 gray (32×32) | 0.51 → 0.78 | 0.439 → 0.055 | 0.45–0.48 vs 0.48 | ❌ already broken at K=2 |

![K boundary](docs/figures/fig_k_boundary.png)

* MNIST has **no boundary within K ≤ 256**: 8-bit digits are generated fine.
* CIFAR is already degenerate at **K = 2** (entropy 0.44 vs 0.88 on MNIST) and gets worse with K.
* Classifier confidence rises to 1.000 on CIFAR while samples are noise — confidence alone is a
  misleading metric.
* The controlling variable is the data's per-row conditional entropy (CE/ln K), not the number
  of levels: MNIST ≤ 0.18 (works), CIFAR ≥ 0.43 (fails).

### 3.3 Bit-plane decomposition: generate each plane, then stack

A natural idea for real images: split an 8-bit grayscale image into binary (or ternary) planes,
train one row-absorption model per plane, generate each plane independently and stack the canvases
back into a grayscale image. We ran it on CIFAR-10 gray (8 binary + 4 ternary planes) with an MNIST control.

![bit-plane stack](docs/figures/fig_bp_stack.png)

| Stack | pair MSE (gen / real) | ratio | class entropy | eff. rank (gen / real) |
|---|---:|---:|---:|---:|
| CIFAR BP4 (4 MSB planes, 16 levels) | 0.1870 / 0.1260 | 1.48× | 0.578 | 18.1 / 7.1 |
| control: real planes, shuffled across images | 0.1844 / 0.1260 | 1.46× | 0.655 | 13.4 / 7.1 |
| control: random binary planes | 0.1889 / 0.1260 | 1.50× | 0.119 | 18.9 / 7.1 |
| CIFAR T4 (4 ternary planes, 81 levels) | 0.1170 / 0.1121 | 1.04× | 0.565 | 15.6 / 6.3 |
| CIFAR BP8 (8 planes, 256 levels) | 0.1663 / 0.1121 | 1.48× | 0.590 | 17.6 / 6.3 |
| MNIST BP4 (control) | 0.0605 / 0.1396 | 0.43× | 0.804 | 11.5 / — |

**Independent plane generation + stacking does not work**, and it fails in two different ways:

* **MNIST → ghost digits.** Each plane is generated well (CE/ln K 0.18–0.24, autocorrelation 0.41–0.46
  vs 0.62–0.71 real), but MNIST bit planes are highly redundant: 2.76 of the 4 bits are shared
  information. Independent planes therefore superimpose four *different* digits. Shuffling real planes
  across images produces the same ghosting, so it is plane independence, not generation quality.
* **CIFAR → salt-and-pepper noise.** Densities match, but the spatial structure of every plane collapses
  (autocorrelation of the MSB plane 0.811 → 0.132). Inter-plane dependence is only 0.12 bit here,
  so the loss is *within-plane* structure.

Per-plane learnability (CE/ln K, binary p0 → p7): CIFAR 0.995, 0.992, 0.983, 0.966, 0.931, 0.857, 0.721,
0.511 (MSB ≡ the K=2 CIFAR model); MNIST p4 → p7: 0.239, 0.229, 0.212, 0.182.

A preregistered "MSE ≤ 1.3× real and entropy ≥ 0.5" criterion is *numerically* met by T4 (1.04×, 0.565)
while the images are noise — the top ternary plane collapses toward its middle level, which lowers pixel
variance. The criterion is reported as failed rather than quietly re-tuned; post-hoc diagnostics
(plane autocorrelation, effective rank 15.6 vs 6.3) reject it.

The fix this suggests is **conditional bit-plane generation** (generate the MSB plane first, then each
lower plane conditioned on the higher ones) rather than independent generation followed by stacking.

### 3.4 3-D grayscale tensors, conditional chains, and mature baselines

The image as a **3-D binary tensor** $X\in\{0,1\}^{H\times W\times G}$ (one-hot over gray levels, or bit
planes), with absorption ("multiply by zero") along different modes. 1.26 M 3-D UNet, 6 k steps:

| Scheme | density gen/real | pair MSE ratio | class entropy | eff. rank gen/real | memo ratio |
|---|---:|---:|---:|---:|---:|
| MNIST 3D-slab (row slabs) | 0.125/0.132 | 0.86× | 0.881 | 10.0/7.7 | 0.64 |
| MNIST 3D-fiber (per-pixel) | 0.138/0.132 | 0.97× | **0.981** | 8.6/7.7 | 0.70 |
| MNIST 3D-level (per gray level) | 0.540/0.132 | 1.16× | 0.192 | 15.4/7.7 | 0.11 |
| MNIST 3D-bits_slab (joint bit planes) | 0.114/0.131 | 0.69× | 0.747 | 11.1/7.7 | 0.55 |
| CIFAR 3D-slab | 0.466/0.480 | 1.09× | 0.417 | 14.1/6.8 | 0.61 |
| CIFAR 3D-fiber | 0.483/0.480 | 1.03× | **0.585** | 10.3/6.8 | 0.69 |
| CIFAR 3D-level | 0.498/0.480 | 1.73× | 0.107 | 19.1/6.8 | 0.45 |
| CIFAR 3D-bits_slab | 0.479/0.479 | 1.66× | 0.287 | 16.4/6.3 | 0.49 |
| MNIST conditional bit chain | 0.117/0.132 | 0.84× | 0.874 | 9.5/7.7 | 0.69 |
| CIFAR conditional bit chain | 0.486/0.480 | 0.23× | 0.108 | 8.3/6.8 | **1.40** |
| MNIST DDPM (baseline) | 0.169/0.131 | 1.01× | 0.977 | 7.6/7.7 | 0.85 |
| CIFAR DDPM (baseline) | 0.554/0.479 | 2.89× | 0.798 | 3.4/6.3 | 1.62 |
| MNIST per-pixel mask, 2-D scalar | **0.033**/0.132 | 0.30× | 0.787 | 9.7/7.7 | 1.07 |
| CIFAR per-pixel mask, 2-D scalar | **0.023**/0.480 | 0.17× | 0.482 | 19.3/6.8 | 1.46 |

1. **Per-pixel masking collapses in 2-D but not in 3-D — and the reason is the architecture, not the encoding.**
   Density (gen / real): 3D-fiber 0.138/0.132 (MNIST) and 0.483/0.480 (CIFAR); 2-D per-pixel mask with
   scalar content 0.033 / 0.023; with **one-hot** content (same 2-D backbone, same budget) 0.046 / 0.019;
   budget-matched (batch 64, 6 k steps) 0.031 / 0.035. My first explanation — that one-hot separates
   "empty canvas" from "gray level 0" — was **refuted** by these controls; what remains is the 3-D
   convolution itself (3x3x3 convolutions and normalisation across the gray axis).
2. **Granularity beats direction**: per-pixel (fiber) > row (slab) > per-level. The per-level scheme fails
   because per-pixel independent decisions cannot satisfy the global histogram constraint — the same
   product-structure mechanism as Theorem 4.
3. **The conditional chain removes the ghosting** on MNIST: fraction of non-zero pixels at intermediate
   levels 0.986 (independent) → 0.867 (joint 3-D) → **0.729** (chain), real 0.608; plane agreement
   0.835 → 0.891 → **0.925**, real 0.935. On CIFAR the same chain turns noise into *memorisation*: 200
   samples hit only 14 training images, top-3 share 87 %, memorisation ratio 1.38.
4. **Against mature schemes**: on MNIST, 3D-fiber (entropy 0.981, eff. rank 8.6, MSE 0.97×) matches DDPM
   (0.977, 7.6, 1.01×). On CIFAR, DDPM at this budget is under-trained — blurry but semantically diverse
   (entropy 0.798, eff. rank 3.4) — while row/fiber absorption gives sharp structureless samples.

### 3.3 Small-sample behaviour: collapse onto memorized images

| Training set | Behaviour | Evidence |
|---|---|---|
| DIV2K, 80 landscapes | collapses onto ~3 memorized images | nearest neighbours fall on 13/80 images; top-3 cover 86 %; MSE to nearest 0.0034 |
| BSDS500, 300 images | collapses onto ~1 image | effective rank 1.73, diversity 0.0019 |
| CIFAR-10, 50 k images | collapses to the mean image | effective rank 1.29, diversity 0.0018 |

## 4. Key figures

| | |
|---|---|
| ![processes](docs/figures/fig1_processes.png) | ![rank](docs/figures/fig3_invariants.png) |
| Three forward processes (invertible / orthogonal / Gaussian) | Rank and row space are invariant under invertible transforms |
| ![row absorb](docs/figures/fig_row_absorb.png) | ![summary](docs/figures/summary_rowABC.png) |
| Zero-multiplication: rank decreases, low-rank rate as a metric | S5-A/B/C on binary MNIST |
| ![cifar](docs/figures/summary_cifar_grayA256.png) | ![div2k](docs/figures/summary_div2k_grayA.png) |
| ![glyph digits](docs/figures/summary_glyph_digits10.png) | ![glyph cjk](docs/figures/summary_glyph_cjk100_complex.png) |
| ![K4 digits](docs/figures/summary_glyphK_digits10_K4.png) | ![K8 cjk](docs/figures/summary_glyphK_cjk100_complex_K8.png) |
| ![K boundary](docs/figures/fig_k_boundary.png) | |
| ![bit-plane stack](docs/figures/fig_bp_stack.png) | ![bit-plane MNIST](docs/figures/fig_bp_stack_mnist.png) |
| ![3D fiber MNIST](docs/figures/summary_t3d_mnist_fiber.png) | ![chain MNIST](docs/figures/summary_ext_mnist_chain.png) |
| 3-D one-hot tensor, per-pixel absorption (MNIST) | Conditional bit-plane chain (MNIST): ghosting removed |
| CIFAR: independent bit planes stacked → noise | MNIST control: stacked planes → ghost digits |
| K sweep: MNIST has no boundary up to 256; CIFAR fails from K=2 | |
| K=4 digit glyphs | K=8 complex CJK glyphs |
| Controlled glyphs: digits10 | Controlled glyphs: complex CJK (ink 0.24) |
| CIFAR grayscale, 256-class head: noise collapse | DIV2K: generated samples are near-copies of a few training images |

## 5. Repository layout

```
docs/reports/     full reports (Chinese, with English abstracts where useful)
docs/figures/     figures used in the reports and this README
src/stage1/       first-stage analysis: elementary-transform experiments (exp.py)
src/mnist/        MNIST / CIFAR / BSDS / DIV2K training and evaluation code
metrics/          JSON metrics for every run reported above
```

Not tracked: datasets (`data/`), checkpoints (`ckpt/`), generated samples (`runs/`);
regenerate with the scripts below.

## 6. Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch numpy pillow matplotlib          # CPU is enough for stage1
python src/stage1/exp.py                            # theory figures (fig1–fig4)

# binary MNIST experiments
python src/mnist/train.py --scheme rowA --steps 12000
python src/mnist/train.py --scheme rowB --steps 12000
python src/mnist/train.py --scheme rowC --steps 12000
python src/mnist/train.py --scheme mask --steps 12000
python src/mnist/eval_row_abc.py

# grayscale
python src/mnist/train_cifar_gray.py --scheme grayA    --steps 20000
python src/mnist/train_cifar_gray.py --scheme grayA256 --steps 20000
python src/mnist/evaluate_cifar_gray.py --scheme grayA256 --n_gen 1000
```

Datasets: MNIST, CIFAR-10, BSDS500 and DIV2K are publicly available; the loading code
expects the standard archives (see `src/mnist/data.py`, `src/mnist/data_cifar.py`,
`src/mnist/div2k.py`).

## 7. Progress and roadmap

**Done**

* Theory notes: invariants of elementary transforms; why invertible versions fail;
  why zero multiplication creates a valid absorbing diffusion (with numeric checks).
* Binary MNIST: S1/S2 baselines, S3 failure modes, S5-A/B/C row absorption with rank
  conditioning (ρ ≈ 0.91), scale-up study.
* Grayscale: continuous-mean and 256-class heads on MNIST and CIFAR; both fail.
* Natural images: DIV2K/BSDS memorization analysis; full-rank statistics.
* Controlled glyph experiments: font-rendered binary text across class counts and stroke complexity.
* K-level quantization (K=2/3/4/8) and the sharpness (CE/ln K) criterion; sampler bug fix and re-runs.
* Bit-plane decomposition (8 binary + 4 ternary planes on CIFAR, MNIST control): independent stacking fails; conditional generation proposed.
* 3-D grayscale tensors (4 absorption modes), conditional bit-plane chains, DDPM / per-pixel-mask baselines (unattended queue, 33 runs).
* **Theory section** (`docs/reports/理论_行吸收扩散.md`): construction/training/generation in linear-algebra language, 14 experimental propositions, and the error decomposition (training loss = conditional entropy + marginal fit error; generation error = training loss − joint conditional entropy).

**Open**

* Formal theory: a criterion in terms of per-row conditional entropy / sample sharpness
  that predicts when row absorption works, memorizes, or collapses to the mean.
* `grayA256` extended runs, larger backbones, better conditional heads (mixture /
  diffusion head) — to separate capacity from data effects.
* Rank-conditioned variants (S5-B/C) on natural images with *effective* rank.
* Longer schedules / parallel unmasking for row-absorption sampling.

## 8. License

MIT — see [LICENSE](LICENSE). The code is research prototype quality; use at your own
risk. No datasets or model weights are redistributed here.

## 9. Authorship, timeline and AI involvement

**Author.** Hongming Chen, School of Mathematical Sciences, South China Normal University
(`MJIF@m.scnu.edu.cn`). The research question, the design of the control experiments, the
invariant/absorbing-state argument, the grading vocabulary used throughout
`docs/reports/` (定理 / 已验证 / 分析 / 猜想 / 存疑), and the choice of what to report and
what to drop are the author's own. Code implementation, experiment execution, figure
rendering, literature lookup and first drafts of the prose were produced with AI
assistance, under that design.

**Traceability.** Every number in this README resolves to a run record in `metrics/*.json`
or to a table in `docs/reports/`; the figures regenerate from `src/`. Nothing here is
carried over from a run that has no record on disk.

**Timeline.** A short, self-contained study rather than a long-running programme — the
repository was assembled and published on 2026-12-11 from the local research directory,
so its creation date is not the start date:

| Date | Milestone |
|---|---|
| 2026-12-07 | `docs/reports/报告.md` — feasibility analysis and literature check; invariants of elementary transforms verified numerically |
| 2026-12-09 | `docs/reports/附注-乘零与秩指标.md` — multiplication by zero repairs the scheme into a valid absorbing diffusion |
| 2026-12-10–11 | S5-A/B/C on binary MNIST, scale-up study, grayscale heads, BSDS500 / DIV2K memorization analysis |
| 2026-12-11 | Repository assembled and published |

**What this repository is not.** It is not a peer-reviewed paper and it does not claim a
new state-of-the-art generative model. The negative results are reported as results. The
open problems in §7 are genuinely open: the per-row conditional-entropy criterion is a
conjecture supported by the experiments here, not a theorem.

**Reproducibility limits, stated plainly.** All runs used one RTX 5070 Laptop GPU (8 GB), a
1.94 M-parameter UNet and fixed seeds. Datasets and checkpoints are not redistributed, so
reproduction needs the official dataset archives (see §6); the reported absolute numbers
should be read as single-machine, single-seed results.

---

# 中文说明

本仓库研究一个问题：**线性代数里的初等变换能否当作扩散模型的加噪过程来生成图像？**
包含理论分析与在 MNIST（二值/灰度）、CIFAR-10、BSDS500、DIV2K 上的实验。

**结论速览**

1. **可逆初等变换不行**：它保住了秩、行空间、奇异值这些"不变量"，恰好是扩散先验必须破坏的东西；
   反向是双射，"去噪"就是求逆，与数据无关。实测 5 000 步后秩与行空间投影矩阵偏差 ≤2×10⁻¹⁵，
   而盲恢复 R² 在几十步内归零；确定性消元方向甚至比随机方向更早不可读（25% 操作数处 0.015 vs 0.363）。
2. **允许乘零就修复了**：零矩阵成为所有图像共用的唯一吸收态，过程变成合法的行粒度吸收扩散
   （与 dLLM 的全 MASK 同构）。二值 MNIST 上 S5-A/B/C 均能出数字（熵 0.867–0.904，多样性 0.15+），
   B/C 的秩条件可控（Spearman ρ≈0.91）。
3. **灰度图**：连续均值头仍失败（MNIST 条带、CIFAR 均值图，熵 0.150）；256 类离散头在
   **MNIST 上可用**（熵 0.757、背景 0.135≈真实 0.131），在 CIFAR 上失败但表现为"统计匹配的噪声"
   （熵 0.225、有效秩 13.8）。与是否满秩无关（CIFAR 灰度数值秩 31.93/32，MNIST 15.01/28）。
4. **小样本时坍缩到记忆的少数图**：DIV2K 80 张 → 生成样本是 3 张训练图的近复制
   （最近邻只落在 13/80 张，top-3 占 86%，MSE 0.0034）；BSDS 300 张 → 坍缩到约 1 张；
   CIFAR 5 万张 → 坍缩到全局均值。
5. **扩规模无收益**：二值方案 5 万数据 × 2.4 万步相对 1.2 万 × 1.2 万，所有指标变化 ≤0.02，
   说明瓶颈在骨干与行粒度条件均值参数化，不在数据量/步数。

**受控字形实验（排除"种类多"的混淆）**：用 HarmonyOS Sans SC 渲染五组二值字形（数字 10 类 / 拉丁 52 类 /
CJK 100 类 × 简单/中/复杂墨量），同 S5-A 流程各 8 000 步。结论：10 类 vs 100 类熵几乎相同（0.921 vs 0.900），
密度吻合（误差 ≤0.01），复杂度从墨量 0.12 到 0.24 全部可生成（熵 0.87–0.92）；复杂度主要改变"记忆倾向"
（记忆比 0.05→0.39）。说明"图像种类数"不是限制因素，二值字形上方案稳定有效。

**分界线不是"二值 vs 灰度"，而是行粒度条件分布的熵与尖锐度（模型可达的 CE/lnK）**：
K 值字形实验（K=2/3/4/8）全部工作；MNIST 灰度 256 类也可用；只有 CIFAR 灰度这类高熵数据
退化。按 CE/lnK 排序：字形 0.05–0.13、MNIST 灰度 ~0.15（可生成）、CIFAR 灰度 ~0.76（统计匹配噪声）。

**理论板块**（`docs/reports/理论_行吸收扩散.md`）：把构造/训练/生成写成线性代数条件，把实验结果写成 14 条待解释命题，
再给出理论解释。核心是定理 4（误差分解）：逐像素独立头的训练损失 = 条件熵 + 边际拟合误差，而**生成误差 = 训练损失 − 联合条件熵**
= 条件总相关 + 边际拟合误差。推论：训练损失是生成误差的上界（故"CE/lnK 小 ⟹ 可生成"是严格结论，反之不成立）；
逐像素掩码扩散（d=1）没有总相关项；次序在模型误设定时起作用。定理 5：总相关 ≤ (d−1)·h_max，即锐度是充分条件。
数值核对：3×3 精确枚举验证链式法则与分解（误差 1e-16 量级）、定理 5 上界 0 次违反、6 个次序的 KL 互不相同。

**K 值边界扫描（MNIST vs CIFAR）**：K=2…256 各 8 000 步。MNIST 的 CE/lnK 稳定在 0.155–0.183，
K 到 256（8-bit）仍可生成、密度吻合——**MNIST 在 256 以内没有边界**；CIFAR 灰度 CE/lnK 从 0.51（K=2）
升到 0.78（K=256），类别熵从 0.439 跌到 0.055——**二值就已失效**。所以边界不在某个 K，而在数据：
判据仍是行粒度条件熵（CE/lnK）。另注意 CIFAR 分类器置信度升到 1.000 但样本是噪声，置信度不能单独用。
详见 `docs/reports/报告_K扫描.md`。

**位平面分解 + 分平面生成 + 堆叠（2026-12-13）**：把 8-bit 灰度拆成二值/三值平面，各平面独立训练行吸收模型，
生成后按位权堆叠。CIFAR 上堆叠结果是**椒盐噪声**（密度吻合，但每个平面的空间自相关塌缩：MSB 平面 0.811→0.132；
平面间依赖只有 0.12 bit）；MNIST 对照上是**重影数字**（单平面生成成功，但 MNIST 的 4 个 MSB 平面有 2.76 bit 冗余，
独立生成等于丢掉它）。结论：独立堆叠不成立，补救方向是**按位条件生成**（先生成 MSB，再条件生成低位平面）。
预注册的 MSE 判据在 T4 上"数值通过"但视觉是噪声（最高三值平面向中间电平塌缩），已如实记录判据失效。
详见 `docs/reports/报告_位平面.md`。

**三维灰度张量、条件链与成熟方案对照（2026-12-13，无人值守 33 项）**：把灰度图写成三维二值张量
（one-hot 或位平面），沿不同模态"乘零"吸收（slab=空间行、fiber=灰度纤维、level=逐灰度层、bits_slab=联合位平面）。
要点：(1) **逐像素掩码在三维下不塌缩、二维下塌缩**（3D-fiber 密度 0.138/0.483；2D 标量 0.033/0.023、2D one-hot 0.046/0.019、预算对齐 0.031/0.035）——最初归因于 one-hot 编码，受控实验已否定，差异来自三维卷积架构；
(2) 粒度比方向重要：逐像素 > 行 > 逐层（level 因全局直方图约束失败）；(3) **条件链基本消除重影**
（MNIST 中间灰度占比 0.986→0.729，平面一致率 0.835→0.925，真实 0.935），但在 CIFAR 上把失败模式从噪声变成
"记忆 14 张训练图"（top-3 占 87%、记忆比 1.38）；(4) 与 DDPM 同预算对照：MNIST 持平（3D-fiber 熵 0.981 vs 0.977），
CIFAR 显著差（DDPM 模糊但语义多样）。详见 `docs/reports/报告_三维张量.md`。

**勘误（2026-12-13）**：此前 256 类采样器有 reshape bug（`(B,K,W)` 未 permute），导致
"灰度 256 类噪声/过亮"的错误结论；修复并重跑后 MNIST 灰度 256 类可辨、CIFAR 为统计匹配噪声。
详见 `docs/reports/报告_K值.md`。

**仓库结构**：`docs/reports/` 完整中文报告；`docs/figures/` 图；`src/stage1/` 第一阶段
（初等变换）分析；`src/mnist/` 全部训练/评估代码；`metrics/` 每次运行的指标 JSON。
数据、权重、生成样本不入库。

**进度**：理论笔记、二值 S1/S2/S3/S5 对照、扩规模、灰度两种输出头、自然图记忆分析均已完成；
开放问题见英文部分第 7 节（条件熵判据的形式化、更大骨干、有效秩条件、更长采样调度）。

**协议**：MIT。代码为研究原型，不附带任何数据或权重；数据请按各数据集官方渠道获取。

**作者与 AI 参与**：作者：陈鸿铭（华南师范大学数学科学学院，`MJIF@m.scnu.edu.cn`）。研究问题、
实验设计与对照方案、"定理 / 已验证 / 分析 / 猜想 / 存疑"的分级口径、结论取舍由本人负责；
代码实现、实验执行、作图、文献检索与报告初稿由 AI 辅助完成。README 与各报告中的每个数字都可
在 `metrics/*.json` 或 `docs/reports/` 的表格里追溯，图可由 `src/` 重新生成。

**时间线**：2026-12-07 可行性分析与文献核查 → 12-09 允许乘零后修复为合法的吸收扩散 →
12-10 至 12-11 二值 S5-A/B/C、扩规模、灰度两种输出头、BSDS/DIV2K 记忆分析 → 12-11 仓库整理发布。
仓库创建时间晚于研究开始时间，各报告的实际日期见文件头。

**本文不声称的**：不是同行评议论文，不声称新的 SOTA 生成模型；§7 的开放问题（行粒度条件熵判据）
目前是实验支持下的猜想，不是定理。复现条件为单机单卡（RTX 5070 Laptop 8 GB）、固定种子，
绝对数值应按此口径解读。
