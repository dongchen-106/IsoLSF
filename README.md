# IsoLSF: Isotropic Large-Kernel Network with Blind Spectral Feedback for Remote Sensing Pansharpening

Official PyTorch implementation and pretrained weights for **IsoLSF** (*submitted to Journal of Applied Remote Sensing*).

**Author:** Dong-Chen Wang (`2024050908016@std.uestc.edu.cn`)  
**Affiliation:** School of Optoelectronic Science and Engineering, University of Electronic Science and Technology of China (UESTC)

---

## Overview

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="IsoLSF Architecture"/>
</p>

Remote sensing pansharpening requires synthesizing fine panchromatic (PAN) spatial structure while maintaining radiometric consistency with low-resolution multispectral (LRMS) observations. Fixed high-pass networks discard informative low- and mid-frequency PAN structure, whereas $1/4$-bottleneck U-Nets ingest coarse LRMS features internally and overshoot the full-resolution cross-scale equilibrium ($D_S \ge |\Delta Q|$) when paired with external observation-consistency feedback.

**IsoLSF** resolves both issues via **inverse-problem operator factorization** across two gradient-decoupled stages:

1. **Resolution-Preserving Isotropic Fusion Trunk (`Iso-Trunk`):** Operating strictly on PAN and bicubic-upsampled LRMS at native spatial resolution (`LRMS-free`) via multi-scale depth-wise large-kernel blocks (`LKBlock`), concentrating its compact capacity (`194.0K` parameters on WV3) purely on spatial-prior synthesis.
2. **Pre-Normalized Bounded PAN-Guided Modulation (`NB-FiLM`):** Executes FP32 channel pre-normalization and bounded hyperbolic tangent affine modulation prior to residual injection, ensuring edge-selective PAN conditioning and stable optimization conditioning across isotropic layers.
3. **Decoupled Blind Learned Spectral Feedback (`Blind LSF`):** Serves as the sole explicit LRMS consistency projector, learning per-band $12\times 12$ degradation kernels directly from training pairs without predefined sensor MTF priors and back-projecting spectral residuals across a stop-gradient (`sg`) boundary to restore cross-scale equilibrium without overshoot.

<p align="center">
  <img src="assets/paradigm_comparison.png" width="96%" alt="IsoLSF Paradigm Comparison"/>
</p>

---

## Repository Structure

```text
IsoLSF/
├── assets/
│   ├── architecture.png            # Overall architecture, LKBlock, and NB-FiLM diagrams
│   ├── paradigm_comparison.png     # Operator factorization comparison and visual trade-offs
│   ├── rr_fr_tradeoff.png          # WV3 factorization ablation and cross-sensor HQNR benchmark
│   └── interp_kernels.png          # Learned per-band 12x12 blind kernels and feedback gains
├── checkpoints/
│   ├── isolsf_wv3.pt               # Pretrained EMA weights for WorldView-3 (8 bands)
│   ├── isolsf_qb.pt                # Pretrained EMA weights for QuickBird (4 bands)
│   └── isolsf_gf2.pt               # Pretrained EMA weights for GaoFen-2 (4 bands)
├── data/
│   └── dataset.py                  # PanCollection HDF5 data loaders
├── models/
│   ├── isolsf.py                   # IsoLSF core network (LKBlock, NB-FiLM, Iso-Trunk, Blind LSF)
│   └── unet_ablation.py            # 1/4-bottleneck U-Net ablation variants
├── utils/
│   ├── common.py                   # Seed, EMA, parameter/GMACs counters, blind kernel analysis
│   └── metrics.py                  # Reduced-resolution and IEEE FP64 full-resolution metrics
├── train.py                        # Training entry point
├── test.py                         # Evaluation & .mat export entry point
├── requirements.txt
└── LICENSE
```

---

## Environment Setup

```bash
git clone https://github.com/dongchen-106/IsoLSF.git
cd IsoLSF
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.x (CUDA & CPU supported).

---

## Dataset Preparation

All experiments use the public **PanCollection** benchmark ([liangjiandeng/PanCollection](https://github.com/liangjiandeng/PanCollection)). Arrange the `.h5` files under your `--data-root` folder as follows:

```text
Pancollection/
├── wv3/
│   ├── train_wv3.h5
│   ├── test_wv3_multiExm1.h5
│   └── test_wv3_OrigScale_multiExm1.h5
├── qb/
│   ├── train_qb.h5
│   ├── test_qb_multiExm1.h5
│   └── test_qb_OrigScale_multiExm1.h5
└── gf2/
    ├── train_gf2.h5
    ├── test_gf2_multiExm1.h5
    └── test_gf2_OrigScale_multiExm1.h5
```

---

## Evaluation with Pretrained Checkpoints

Evaluate the shipped EMA checkpoints across all three sensors:

```bash
# WorldView-3
python test.py --dataset wv3 --data-root /path/to/Pancollection --checkpoint checkpoints/isolsf_wv3.pt

# QuickBird
python test.py --dataset qb --data-root /path/to/Pancollection --checkpoint checkpoints/isolsf_qb.pt

# GaoFen-2
python test.py --dataset gf2 --data-root /path/to/Pancollection --checkpoint checkpoints/isolsf_gf2.pt
```

Add `--save-mat-dir outputs/mats` to export `.mat` fusion predictions or `--save-json outputs/metrics.json` to save full evaluation metrics.

---

## Training

**IsoLSF** uses a warm-started two-stage cosine schedule under mixed precision:

### WorldView-3 (8 bands)
```bash
python train.py --dataset wv3 --data-root /path/to/Pancollection --epochs 120 --batch-size 128 --lr 8e-4 --output-dir outputs/wv3_stage1
python train.py --dataset wv3 --data-root /path/to/Pancollection --epochs 200 --batch-size 128 --lr 3e-4 --resume-ema outputs/wv3_stage1/isolsf_wv3_ema.pt --output-dir outputs/wv3_stage2
```

### QuickBird (4 bands)
```bash
python train.py --dataset qb --data-root /path/to/Pancollection --epochs 100 --batch-size 128 --lr 8e-4 --output-dir outputs/qb_stage1
python train.py --dataset qb --data-root /path/to/Pancollection --epochs 120 --batch-size 128 --lr 3e-4 --resume-ema outputs/qb_stage1/isolsf_qb_ema.pt --output-dir outputs/qb_stage2_p1
python train.py --dataset qb --data-root /path/to/Pancollection --epochs 20 --batch-size 64 --lr 8e-5 --resume-ema outputs/qb_stage2_p1/isolsf_qb_ema.pt --output-dir outputs/qb_stage2_p2
```

### GaoFen-2 (4 bands)
```bash
python train.py --dataset gf2 --data-root /path/to/Pancollection --epochs 100 --batch-size 128 --lr 6e-4 --output-dir outputs/gf2_stage1
python train.py --dataset gf2 --data-root /path/to/Pancollection --epochs 200 --batch-size 128 --lr 2.5e-4 --resume-ema outputs/gf2_stage1/isolsf_gf2_ema.pt --output-dir outputs/gf2_stage2
```

To reproduce the architectural ablation variants (`isolsf_no_lsf`, `unet_base`, `unet_lsf`), pass `--arch <variant>` to `train.py`.

---

## Main Benchmark Results

Profiled uniformly at $512\times 512$ full resolution in PyTorch eager FP32 on an NVIDIA GeForce RTX 4090 (batch size 1):

| Sensor | Params (K) | GMACs @ 512 | RTX 4090 (ms/img) | PSNR ↑ | SSIM ↑ | SAM ↓ | ERGAS ↓ | $D_\lambda$ ↓ | $D_S$ ↓ | HQNR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WV3** (`L=8`) | 274.9 | 70.51 | 30.72 | 39.120 ± 2.570 | 0.974 ± 0.007 | 2.912 ± 0.539 | 2.139 ± 0.454 | 0.0166 ± 0.0062 | 0.0269 ± 0.0073 | **0.9570 ± 0.0121** |
| **QB** (`L=4`) | 264.0 | 67.76 | 30.32 | 38.365 ± 1.754 | 0.960 ± 0.004 | 4.465 ± 0.738 | 3.691 ± 0.266 | 0.0508 ± 0.0162 | 0.0328 ± 0.0129 | **0.9182 ± 0.0263** |
| **GF2** (`L=4`) | 264.0 | 67.76 | 30.32 | 43.191 ± 1.517 | 0.981 ± 0.004 | 0.719 ± 0.127 | 0.652 ± 0.104 | 0.0171 ± 0.0089 | 0.0367 ± 0.0078 | **0.9468 ± 0.0102** |

---

## Efficiency & Interpretability Highlights

- **Efficiency vs. Universal Diffusion Models:** On WorldView-3, **IsoLSF** (`274.9K` params, `70.51` GMACs, `30.72` ms/img) uses **119× fewer parameters**, **40.2× fewer GMACs**, and **20.0× faster RTX 4090 inference** than FoundPS (`32.76M` params, `2,836.75` GMACs, `613.47` ms/img over 3 DDIM steps), while saving **57.7%–62.4%** parameters relative to $1/4$-bottleneck U-Net baselines (`PureU-Net-Base` / `PureU-Net-LSF`).
- **Physical Sensor Optics Recovery:** Strictly from reduced-resolution pairs, **Blind LSF** recovers exact stride-4 sub-pixel sampling offsets (`(+0.50, +0.50)` px on WV3 and `(+0.49, +0.50)` px on GF2) and reproduces each sensor's Nyquist-MTF per-band optical blur ordering.

<p align="center">
  <img src="assets/rr_fr_tradeoff.png" width="96%" alt="IsoLSF Factorization Ablation and Cross-Sensor HQNR"/>
</p>

<p align="center">
  <img src="assets/interp_kernels.png" width="96%" alt="Learned Per-Band 12x12 Blind Degradation Kernels"/>
</p>

---

## Acknowledgments

We thank the authors of [PanCollection](https://github.com/liangjiandeng/PanCollection) for providing the unified datasets and evaluation protocols.

## Citation

If you find this repository helpful, please consider citing:

```bibtex
@article{Wang2026IsoLSF,
  author  = {Wang, Dong-Chen},
  title   = {IsoLSF: Isotropic Large-Kernel Network with Blind Spectral Feedback for Remote Sensing Pansharpening},
  journal = {Journal of Applied Remote Sensing},
  year    = {2026}
}
```
