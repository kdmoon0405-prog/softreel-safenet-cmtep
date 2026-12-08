# -*- coding: utf-8 -*-
"""Unit tests verifying CM-TEP mathematical invariants and SafeNet-DiffCMTEP gradient flow."""
from __future__ import annotations

import numpy as np
import torch

from softreel_cmtep import (
    DifferentiableCMTEPLayer,
    RingEnvelopeTracker,
    SafeNetRefiner,
    exact_window_frames,
    linear_to_srgb,
    srgb_to_linear,
)


def test_exact_window_frames_no_float_overshoot():
    assert exact_window_frames(30.0, 33.3333) == 1
    assert exact_window_frames(30.0, 66.6667) == 2
    assert exact_window_frames(30.0, 100.0) == 3
    assert exact_window_frames(30.0, 166.6667) == 5
    assert exact_window_frames(60.0, 166.6667) == 10
    assert exact_window_frames(24.0, 166.6667) == 4
    assert exact_window_frames(30.0, 100.0, history_frames=5) == 5


def test_srgb_roundtrip():
    vals = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    rt = linear_to_srgb(srgb_to_linear(vals))
    assert np.array_equal(vals, rt)


def test_proposition_1_2_3_zero_envelope_violations_and_gamut():
    torch.manual_seed(0)
    layer = DifferentiableCMTEPLayer(duv_step=0.0533, delta_r=15.0 / 320.0, cliff_ratio=4.6)
    P = torch.rand(4, 3, 32, 32)
    X_in = torch.rand(4, 3, 32, 32)
    py = layer.lum(P)
    per = torch.clamp(layer.ered_signed(P), min=0.0)
    y_lo = torch.clamp(py - 0.08, 0.0, 1.0)
    y_hi = torch.clamp(py + 0.08, 0.0, 1.0)
    er_lo = torch.clamp(per - 15.0 / 320.0, 0.0, 1.0)
    er_hi = torch.clamp(per + 15.0 / 320.0, 0.0, 1.0)

    out = layer(X_in, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True, enable_cliff=True)
    assert float(out.min()) >= -1e-6 and float(out.max()) <= 1.0 + 1e-6
    yo = layer.lum(out)
    ero = torch.clamp(layer.ered_signed(out), min=0.0)
    assert float((yo - y_hi).max()) <= 1e-4
    assert float((y_lo - yo).max()) <= 1e-4
    assert float((ero - er_hi).max()) <= 1e-4
    assert float((er_lo - ero).max()) <= 1e-4


def test_saturation_cliff_guard_blocks_080_exit():
    layer = DifferentiableCMTEPLayer(duv_step=0.16, delta_r=15.0 / 320.0, cliff_ratio=4.6)
    # Desaturated red just above r/(r+g+b)=0.821 with E_red*320 > 20 -> jumping to pure blue
    P = torch.tensor([0.30, 0.03, 0.03], dtype=torch.float32).view(1, 3, 1, 1)
    X_blue = torch.tensor([0.04, 0.04, 0.50], dtype=torch.float32).view(1, 3, 1, 1)
    py = layer.lum(P)
    per = torch.clamp(layer.ered_signed(P), min=0.0)
    out = layer(
        X_blue, P,
        torch.clamp(py - 0.08, 0, 1), torch.clamp(py + 0.08, 0, 1),
        torch.clamp(per - 15.0 / 320.0, 0, 1), torch.clamp(per + 15.0 / 320.0, 0, 1),
        enable_kkt=False, enable_cliff=True,
    )
    r, g, b = float(out[0, 0, 0, 0]), float(out[0, 1, 0, 0]), float(out[0, 2, 0, 0])
    assert r / (r + g + b) >= 0.80  # Never falls off EA IRIS 0.80 cliff!


def test_safenet_end_to_end_differentiability():
    torch.manual_seed(42)
    model = SafeNetRefiner(ch=16)
    P = torch.rand(2, 3, 32, 32)
    X = torch.rand(2, 3, 32, 32)
    py = model.safety_layer.lum(P)
    per = torch.clamp(model.safety_layer.ered_signed(P), min=0.0)
    out, _ = model(
        X, P,
        torch.clamp(py - 0.08, 0, 1), torch.clamp(py + 0.08, 0, 1),
        torch.clamp(per - 15.0 / 320.0, 0, 1), torch.clamp(per + 15.0 / 320.0, 0, 1),
        hard_safety=True,
    )
    loss = (out - X).abs().mean()
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_ring_envelope_infeasible_onset_fallback():
    tr = RingEnvelopeTracker(W=5, delta=0.08)
    tr.reset(np.full((4, 4), 0.10, np.float32))
    tr.append(np.full((4, 4), 0.90, np.float32))  # spread 0.80 >> 2*0.08 -> infeasible
    lo, hi = tr.interval(np.full((4, 4), 0.90, np.float32))
    assert np.all(lo <= hi)
    assert np.allclose(hi - lo, 2.0 * (0.08 / 5.0), atol=1e-5)


def test_residual_gate_zero_distortion_on_already_safe_pixels():
    torch.manual_seed(7)
    model = SafeNetRefiner(ch=16, residual_gate=True)
    # Give tail non-zero random weights to simulate a trained CNN
    torch.nn.init.normal_(model.tail.weight, std=0.2)
    torch.nn.init.normal_(model.tail.bias, std=0.2)
    P = torch.full((1, 3, 16, 16), 0.40)
    X_safe = torch.full((1, 3, 16, 16), 0.42)  # Well inside [0.32, 0.48] safe envelope
    py = model.safety_layer.lum(P)
    per = torch.clamp(model.safety_layer.ered_signed(P), min=0.0)
    out, b_kkt = model(
        X_safe, P,
        torch.clamp(py - 0.08, 0, 1), torch.clamp(py + 0.08, 0, 1),
        torch.clamp(per - 15.0 / 320.0, 0, 1), torch.clamp(per + 15.0 / 320.0, 0, 1),
        hard_safety=True,
    )
    assert float((out - X_safe).detach().abs().max()) < 1e-6


def test_end_to_end_causal_video_filter_zero_post_violations():
    from softreel_cmtep import CMTEPVideoFilter, FilterConfig

    flt = CMTEPVideoFilter(30.0, FilterConfig(mode="ray", history_frames=5))
    h, w = 64, 64
    for t in range(30):
        val = 235 if (t % 6) < 3 else 15
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        out = flt.push_rgb(frame)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
    assert flt.stats["armed_frames"] > 0
    assert flt.stats["post_y_viol_px"] == 0
    assert flt.stats["post_er_viol_px"] == 0


def test_motion_warp_mode_runs_and_preserves_shape():
    from softreel_cmtep import CMTEPVideoFilter, FilterConfig

    flt = CMTEPVideoFilter(30.0, FilterConfig(mode="kkt", history_frames=5, enable_motion_warp=True))
    h, w = 64, 64
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[12:52, 12:52] = 180
    for t in range(12):
        shifted = np.roll(base, shift=t * 2, axis=1)
        if (t % 4) < 2:
            shifted = np.clip(shifted.astype(np.int32) + 55, 0, 255).astype(np.uint8)
        out = flt.push_rgb(shifted)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
    assert flt.stats["frames"] == 12


def test_080_08214_band_counterexample_blocked():
    """Verify dual-plane cliff guard blocks 0.81 -> 0.79 transitions inside [0.80, 0.8214)."""
    layer = DifferentiableCMTEPLayer(duv_step=0.16, delta_r=15.0 / 320.0, cliff_ratio=4.6)
    P = torch.tensor([0.405, 0.0475, 0.0475], dtype=torch.float32).view(1, 3, 1, 1)  # r/(r+g+b) = 0.81
    X = torch.tensor([0.395, 0.0525, 0.0525], dtype=torch.float32).view(1, 3, 1, 1)  # r/(r+g+b) = 0.79
    py = layer.lum(P)
    per = torch.clamp(layer.ered_signed(P), min=0.0)
    out = layer(
        X, P,
        torch.clamp(py - 0.08, 0, 1), torch.clamp(py + 0.08, 0, 1),
        torch.clamp(per - 15.0 / 320.0, 0, 1), torch.clamp(per + 15.0 / 320.0, 0, 1),
        enable_kkt=False, enable_cliff=True,
    )
    r, g, b = float(out[0, 0, 0, 0]), float(out[0, 1, 0, 0]), float(out[0, 2, 0, 0])
    assert r / (r + g + b) >= 0.80 - 1e-6


def test_coherence_gated_warp_rejects_static_strobe_and_warps_coherent_pan():
    from softreel_cmtep import CMTEPVideoFilter, FilterConfig

    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = (128.0 + 45.0 * np.sin(xx / 4.0) * np.cos(yy / 4.0)).astype(np.float32)
    base = np.stack([tex, tex, tex], axis=-1)

    # 1) Static camera with pure global brightness strobe: coherence gate should skip warping
    flt_static = CMTEPVideoFilter(
        30.0,
        FilterConfig(mode="kkt", history_frames=5, enable_motion_warp=True, warp_coherence_gate=True, warp_coherence_thr=0.65),
    )
    for t in range(10):
        gain = 1.35 if (t % 2 == 0) else 0.65
        fr = np.clip(base * gain, 0, 255).astype(np.uint8)
        flt_static.push_rgb(fr)
    assert flt_static.stats["warped_frames"] == 0

    # 2) Coherent global horizontal pan (4 px/frame): coherence gate should engage warping
    flt_pan = CMTEPVideoFilter(
        30.0,
        FilterConfig(mode="kkt", history_frames=5, enable_motion_warp=True, warp_coherence_gate=True, warp_coherence_thr=0.65),
    )
    for t in range(10):
        fr = np.roll(np.clip(base, 0, 255).astype(np.uint8), shift=t * 4, axis=1)
        flt_pan.push_rgb(fr)
    assert flt_pan.stats["warped_frames"] > 0
