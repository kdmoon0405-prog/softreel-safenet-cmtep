# SafeNet-DiffCMTEP: Causal Multi-Constraint Temporal Envelope Projection for Dual-Standard Photosensitive Flash Mitigation

[![CI](https://github.com/kdmoon0405-prog/softreel-safenet-cmtep/actions/workflows/ci.yml/badge.svg)](https://github.com/kdmoon0405-prog/softreel-safenet-cmtep/actions/workflows/ci.yml)

Standalone reproducible Python package, zero-frame-latency video filter CLI, PyTorch differentiable safety layer, unit tests, 300-DPI figures, and compiled IEEEtran LaTeX manuscript for dual-standard (ITU-R BT.1702-3 / WCAG 2.2 / EA IRIS 1.1.0) photosensitive flash mitigation in short-form (9:16) video.

## Key Verified Results (EA IRIS 1.1.0 + `pse_bt1702` + `pv50` + `pv167`)

| Method | Suite B IRIS (9) | Suite B ALL4 (9) | Suite B VMAF | Suite D ALL4 (4) | Suite D VMAF | Suite E Real Neg VMAF (4/4 IRIS) | `02_flash_2hz` VMAF |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: |
| Unprocessed (`orig`) | 0/9 | 0/9 | 100.00 | 0/4 | 100.00 | 100.00 | 100.00 |
| `Neural-SoftPenalty v5` (gated AI, imm.) | 6/9 | 3/9 | 58.44 | 1/4 | 35.82 | 99.97 | — |
| `Neural-SoftPenalty v5` (gated + 2.5 Hz) | 5/9 | 2/9 | 60.88 | 0/4 | 41.90 | 99.97 | 97.43 |
| `SafeNet-DiffCMTEP v4` (ungated) | **9/9** | 8/9 | 73.78 | **4/4** | 52.53 | — | 97.43 |
| `CM-TEP-KKT` (+ 2.5 Hz Gate) | **9/9** | 4/9 | **79.84** | 1/4 (`4/4` IRIS) | **62.03** | **99.97** | **97.43** |
| `CM-TEP-Ray` (Exact `W=5`, immediate) | **9/9** | **9/9** | 76.73 | **4/4** | 58.58 | 99.12 | 83.67 |
| **`SafeNet-DiffCMTEP v5` (Gated + 2.5 Hz)** | **9/9** | **9/9** | **77.92** | **4/4** | **60.02** | **99.97** | **97.43** |

- **Exact Integer Window Sweep (`W=1..6`, 30 fps):** `ALL4` rises monotonically `0/4 (W=1) -> 1/4 (W=2) -> 2/4 (W=3) -> 4/4 (W=4) -> 4/4 (W=5, peak VMAF 71.12) -> 4/4 (W=6)`.
- **Decoupled Red Ablations (8 red clips):** `no_ered_only` `2/8` IRIS -> `no_cliff_only` `7/8` IRIS -> `CM-TEP-Ray` `8/8` (`VMAF 90.56`) -> `CM-TEP-KKT` `8/8` (`VMAF 92.19`).
- **Suite E Flash Overlays on Xiph.org 9:16 Camera Bases (`foreman`, `bus`, `stefan`, `mobile`):** Static and warped `CM-TEP-KKT` and `SafeNet v5` preserve all 4 unmodified natural-motion controls at `99.97` VMAF (`SSIM 1.0000`, `4/4` IRIS/BT). On the 4 moving-camera flash overlays, `legacy_strong` passes `2/4` IRIS (`0/4` ALL4), static-ring CM-TEP/SafeNet pass `4/4` ALL4 (`pv50=pv167=0.00 s`), and enabling Farneback optical-flow ring warping raises `CM-TEP-KKT` VMAF from `14.68` to `28.93` (`SSIM 0.6558 -> 0.7645`, `PSNRout 19.39 -> 24.96 dB`, `4/4` EA IRIS & BT `flash_s=red_s=0.00 s`, with static-pixel `ALL4` shifting from `4/4` to `1/4`: `e06_bus` `2.43/2.50 s` and `e07_stefan` `1.60/1.93 s` match or fall below unmodified controls, while `e05_foreman` introduces `0.73/1.87 s`).
- **Cross-Codec Resilience (H.264 CRF 16/23/28 + HEVC CRF 23, 12 runs):** `CM-TEP` `12/12` vs. `legacy_strong` `4/12`.

## Quickstart, CLI, and Unit Tests

```bash
pip install -r requirements.txt
pytest -q tests
python scripts/run_synthetic_demo.py

# Filter any video via standalone CLI:
python -m softreel_cmtep.cli input.mp4 output.mp4 --mode kkt --freq-gate
```

## Repository Structure

```text
softreel-safenet-cmtep/
├── softreel_cmtep/
│   ├── __init__.py
│   ├── core.py           # DifferentiableCMTEPLayer, SafeNetRefiner (residual-gated), RingEnvelopeTracker
│   ├── filter.py         # Zero-dependency CMTEPVideoFilter (ray / kkt / safenet_hard)
│   └── cli.py            # CLI entry point: python -m softreel_cmtep.cli
├── scripts/
│   └── run_synthetic_demo.py
├── tests/
│   └── test_cmtep.py     # 8 pytest invariant, gradient-flow, residual-gate & end-to-end filter tests
├── paper/                # IEEEtran LaTeX manuscript (main.tex, references.bib, main.pdf, figures/*.pdf)
├── results/              # Archived v3, v4, and v5 real-world CSV/JSON outputs & SHA-256 manifest
├── checkpoints/          # Trained SafeNet-DiffCMTEP & Neural-SoftPenalty v4/v5 PyTorch weights
├── .github/workflows/ci.yml
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```
