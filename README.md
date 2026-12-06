# SafeNet-DiffCMTEP: Causal Multi-Constraint Temporal Envelope Projection for Dual-Standard Photosensitive Flash Mitigation

Standalone reproducible code, PyTorch differentiable safety layer, unit tests, 300-DPI figures, and LaTeX manuscript for zero-frame-latency photosensitive flash mitigation in short-form (9:16) video.

## Key Verified Results (EA IRIS 1.1.0 + `pse_bt1702` + `pv50` + `pv167`)

| Method | Suite B IRIS (9) | Suite B ALL4 (9) | Suite B VMAF | Suite B PSNRout (dB) | Suite D (24/60fps+Motion) ALL4 (4) | `02_flash_2hz` VMAF |
| --- | :---: | :---: | ---: | ---: | :---: | ---: |
| Unprocessed (`orig`) | 0/9 | 0/9 | 100.00 | 60.00 | 0/4 | 100.00 |
| `Neural-SoftPenalty` (46k CNN, soft loss) | 1/9 | 1/9 | 57.58 | 38.83 | 0/4 | 97.43 |
| `SafeNet-DiffCMTEP` (46k CNN + DiffCMTEP) | **9/9** | 8/9 | 73.78 | 37.91 | **4/4** | 97.43 |
| `CM-TEP-KKT` (+ 2.5 Hz Freq Gate) | **9/9** | 4/9 | **79.84** | **47.62** | 1/4 (`4/4` IRIS) | **97.43** (`60.0 dB`) |
| **`CM-TEP-Ray` (Exact `W=5`, immediate)** | **9/9** | **9/9** | 76.73 | 45.76 | **4/4** | 83.67 |

- **Exact Integer Window Sweep (`W=1..6`, 30 fps):** `ALL4` rises monotonically `0/4 (W=1) -> 1/4 (W=2) -> 2/4 (W=3) -> 4/4 (W=4) -> 4/4 (W=5, peak VMAF 71.12) -> 4/4 (W=6)`.
- **Independent Red Ablations (8 red clips):** `no_ered_only` `2/8` IRIS -> `no_cliff_only` `7/8` IRIS -> `CM-TEP-Ray` `8/8` (`VMAF 90.56`) -> `CM-TEP-KKT` `8/8` (`VMAF 92.19`).
- **Cross-Codec Resilience (H.264 CRF 16/23/28 + HEVC CRF 23, 12 runs):** `CM-TEP` `12/12` vs. `legacy_strong` `4/12`.

## Quickstart & Unit Tests

```bash
pip install -r requirements.txt
pytest -q tests
```

## Repository Structure

```text
softreel-safenet-cmtep/
├── softreel_cmtep/       # Standalone PyTorch DifferentiableCMTEPLayer, SafeNetRefiner, RingEnvelopeTracker
├── tests/                # pytest mathematical invariant & gradient-flow verification (6 tests)
├── paper/                # IEEE/Elsevier LaTeX manuscript (main.tex, references.bib, figures/*.pdf)
├── results/              # Archived CSV/JSON benchmark outputs & SHA-256 manifest
├── checkpoints/          # Trained SafeNet-DiffCMTEP & Neural-SoftPenalty PyTorch weights
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── requirements.txt
```
