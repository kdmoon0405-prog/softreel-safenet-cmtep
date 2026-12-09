# SafeNet-DiffCMTEP: Causal Multi-Constraint Temporal Envelope Projection for Dual-Standard Photosensitive Flash Mitigation

[![CI](https://github.com/kdmoon0405-prog/softreel-safenet-cmtep/actions/workflows/ci.yml/badge.svg)](https://github.com/kdmoon0405-prog/softreel-safenet-cmtep/actions/workflows/ci.yml)

Standalone reproducible Python package, zero-frame-latency video filter CLI (including optional Farneback optical-flow ring warping), PyTorch differentiable safety layer, unit tests, 300-DPI figures (architecture diagram + qualitative video frame comparisons), and compiled IEEEtran LaTeX manuscript for dual-standard (ITU-R BT.1702-3 / WCAG 2.2 / EA IRIS 1.1.0) photosensitive flash mitigation in short-form (9:16) video.

![Causal CM-TEP and SafeNet-DiffCMTEP Pipeline](paper/figures/fig0_architecture_pipeline.png)

![Qualitative H.264 Peak-Flash Comparisons and 4x Residual Maps](paper/figures/fig7_qualitative_video_comparison.png)

![6-Frame Consecutive 720x1280 HD Temporal Suppression at CRF 23 and Harsh CRF 32](paper/figures/fig8_temporal_sequence_strip.png)

![Suite E Four-Regime Camera Gallery with 2x Zoomed Detail Insets](paper/figures/fig9_suite_e_cohwarp_gallery.png)

## Key Verified Results (EA IRIS 1.1.0 + `pse_bt1702` + `pv50` + `pv167`)

| Method | Suite B IRIS (9) | Suite B ALL4 (9) | Suite B VMAF | Suite D ALL4 (4) | Suite D VMAF | Suite E 8-Base Neg VMAF (8/8 IRIS) | `02_flash_2hz` VMAF |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: |
| Unprocessed (`orig`) | 0/9 | 0/9 | 100.00 | 0/4 | 100.00 | 100.00 | 100.00 |
| Causal IIR EMA ($\alpha=0.25$) | 2/9 | 1/9 | 65.65 | — | — | — | — |
| Causal 5-Frame FIR Avg (`tavg_w5`) | 4/9 | 1/9 | 65.91 | — | — | — | — |
| Causal 5-Frame Median (`tmed_w5`) | 1/9 | 1/9 | 76.05 | — | — | — | — |
| `Neural-SoftPenalty v5` (act, imm.) | 6/9 | 3/9 | 58.44 | 1/4 | 35.82 | 99.97 (4-base) | — |
| `Neural-SoftPenalty v5` (act, +2.5 Hz) | 5/9 | 2/9 | 60.88 | 0/4 | 41.90 | 99.97 (4-base) | 97.43 |
| `SafeNet-DiffCMTEP v4` (no-act, +2.5 Hz) | **9/9** | 8/9 | 73.78 | **4/4** | 52.53 | — | 97.43 |
| `CM-TEP-KKT` (+2.5 Hz) | **9/9** | 4/9 | **79.84** | 1/4 (`4/4` IRIS) | **62.03** | **99.67** | **97.43** |
| `CM-TEP-Ray` ($W=5$, imm.) | **9/9** | **9/9** | 76.73 | **4/4** | 58.58 | 99.12 (4-base) | 83.67 |
| **`SafeNet-DiffCMTEP v5` (act, +2.5 Hz)** | **9/9** | **9/9** | **77.92** | **4/4** | **60.02** | **99.67** | **97.43** |

- **Exact Integer Window Sweep (`W=1..6`, 30 fps):** `ALL4` rises monotonically `0/4 (W=1) -> 1/4 (W=2) -> 2/4 (W=3) -> 4/4 (W=4) -> 4/4 (W=5, peak VMAF 71.12) -> 4/4 (W=6)`.
- **Decoupled Red Ablations (8 red clips):** `no_ered_only` `2/8` IRIS -> `no_cliff_only` `7/8` IRIS -> `CM-TEP-Ray` `8/8` (`VMAF 90.56`) -> `CM-TEP-KKT` `8/8` (`VMAF 92.19`).
- **Suite E 8-Base Real Camera Audit (16 clips: `foreman`, `bus`, `stefan`, `mobile`, `coastguard`, `hall_monitor`, `news`, `tempete`):** Static and warped `CM-TEP-KKT` and `SafeNet v5` preserve all `8/8` unmodified controls at `99.67` VMAF (`SSIM 1.0000`, vs. `legacy_strong` `96.84`). On the `8` controlled flash overlays, all `CM-TEP-KKT` warping modes retain **`8/8` EA IRIS & BT passes** (`flash_s=red_s=0.00 s`), forming a clean compliance–fidelity frontier: static `CM-TEP-KKT` passes **`8/8` ALL4** (`29.39` VMAF, `0.7376` SSIM); **coherence-gated warping (`CohWarp`, z-score norm + $C\ge 0.65$, `results/softreel_v55_coherence_warp_suite_e8.json`)** lifts `ALL4` from `3/8` to **`5/8`** (`31.48` VMAF, `0.7614` SSIM, restoring `e05_foreman` and `e14_hall_monitor`); and ungated warping reaches `36.22` VMAF (`14.68 -> 28.93` on 4 fast-panning bases, `3/8` ALL4 via static-pixel `pv50`/`pv167`).
- **720×1280 HD Harsh Compression Stress Test (H.264 CRF 23 & CRF 32, 20 runs) & CPU/GPU Runtime Profiling:** Zero CRF 32 compliance regressions (`CM-TEP-Ray` and `SafeNet v5` pass `4/4` ALL4 at `0.00 s`; `CM-TEP-KKT` passes `4/4` IRIS/BT at `82.35`/`73.76` mean VMAF). End-to-end 4-thread CPU profiling keeps detection $O(1)$ (`~30–76 ms`) while pixelwise stages take `>85%` of HD latency; on an **NVIDIA Tesla T4 GPU** (`results/softreel_gpu_latency.json`), GPU-resident core kernels (`W=5` ring + `DifferentiableCMTEPLayer`, excl. detection/detail/codec I/O) reach **`322.7 fps` (270p)**, **`251.5 fps` (480p)**, **`89.6 fps` (720p HD, `11.17 ms`, `297 MB` VRAM)**, and **`39.5 fps` (1080p FHD, `25.34 ms`, `665 MB` VRAM)** (`max_y_viol <= 1.2e-7`), while `SafeNet v5` (FP16 AMP + FP32 safety layer) attains **`72.0 fps` (270p)**, **`25.6 fps` (480p)**, **`10.8 fps` (720p)**, and **`4.8 fps` (1080p)**.
- **Cross-Codec Resilience (Suite C: H.264 CRF 16/23/28 + HEVC CRF 23, 12 runs):** `CM-TEP` `12/12` vs. `legacy_strong` `4/12`.

## Quickstart, CLI, and Unit Tests

```bash
pip install -r requirements.txt
pytest -q tests
python scripts/run_synthetic_demo.py

# Filter any video via standalone CLI (with optional causal 2.5 Hz gate & optical-flow ring warping):
python -m softreel_cmtep.cli input.mp4 output.mp4 --mode kkt --freq-gate --motion-warp
```

## Repository Structure

```text
softreel-safenet-cmtep/
├── softreel_cmtep/
│   ├── __init__.py
│   ├── core.py           # DifferentiableCMTEPLayer, SafeNetRefiner (residual-gated), RingEnvelopeTracker
│   ├── filter.py         # Zero-dependency CMTEPVideoFilter (ray / kkt / safenet_hard + Farneback warp)
│   └── cli.py            # CLI entry point: python -m softreel_cmtep.cli
├── scripts/
│   └── run_synthetic_demo.py
├── tests/
│   └── test_cmtep.py     # 11 pytest invariant, gradient-flow, residual-gate, 0.80 cliff-band, coh-warp & filter tests
├── paper/                # IEEEtran LaTeX manuscript (main.tex, references.bib, main.pdf, figures/fig0..fig9)
├── results/              # Archived v3..v5.6 (classical baselines, matched 2x2, 8-base Suite E + CohWarp, HD/CPU, Tesla T4 CUDA) CSV/JSONs
├── checkpoints/          # Trained SafeNet-DiffCMTEP & Neural-SoftPenalty v4/v5 PyTorch weights
├── .github/workflows/ci.yml
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```
