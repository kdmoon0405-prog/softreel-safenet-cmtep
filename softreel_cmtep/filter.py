# -*- coding: utf-8 -*-
"""Self-contained zero-frame-latency CM-TEP / SafeNet-DiffCMTEP video filter (zero external path deps)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .core import (
    DifferentiableCMTEPLayer,
    RingEnvelopeTracker,
    SafeNetRefiner,
    exact_window_frames,
    linear_to_srgb,
    srgb_to_linear,
)


def _linear_y(lin_rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]).astype(np.float32)


def _linear_ered(lin_rgb: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, lin_rgb[..., 0] - lin_rgb[..., 1] - lin_rgb[..., 2]).astype(np.float32)


def _fast_gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 12.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    dw, dh = max(4, w // 4), max(4, h // 4)
    small = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
    bs = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
    return cv2.resize(bs, (w, h), interpolation=cv2.INTER_LINEAR)


@dataclass
class FilterConfig:
    mode: str = "ray"                    # "ray" | "kkt" | "safenet_hard" | "neural_soft"
    history_ms: float = 166.6667         # Exact W=5 @ 30fps, W=10 @ 60fps, W=4 @ 24fps
    history_frames: int | None = None    # Optional explicit integer W override
    delta_lum_cd: float = 16.0           # SDR luminance budget (<20 cd/m^2 with 4 cd/m^2 codec margin)
    delta_ered_320: float = 15.0         # Linear red-excess budget (<20 on 320 scale)
    duv_window: float = 0.16             # CIE 1976 u'v' chord budget across min(W, 3) frames
    red_cliff_ratio: float = 4.6         # Half-space guard against EA IRIS R/(R+G+B)=0.80 cliff
    detail_sigma: float = 32.0           # Multiscale detail restoration scale (ray/kkt modes)
    enable_freq_gate: bool = False       # Causal 2.5 Hz gate (>=5 transitions / 1.0s)
    freq_gate_min_trans: int = 5
    enable_motion_warp: bool = False     # Half-res Farneback optical-flow warping of history rings
    warp_coherence_gate: bool = False    # Require photometric z-score norm + directional flow coherence
    warp_coherence_thr: float = 0.65     # Min ||mean(flow)|| / mean(||flow||) for global camera pan
    short_side: int = 240                # Analysis resolution for causal hazard mask
    residual_gate: bool = True           # Gate SafeNet residual by projection activity
    ckpt_path: str | None = None


class CMTEPVideoFilter:
    """Zero-frame-latency causal video filter implementing CM-TEP-Ray, CM-TEP-KKT, and SafeNet-DiffCMTEP."""

    def __init__(self, fps: float, cfg: FilterConfig | None = None, model: SafeNetRefiner | None = None):
        self.cfg = cfg or FilterConfig()
        self.fps = float(fps)
        self.W = exact_window_frames(self.fps, self.cfg.history_ms, self.cfg.history_frames)
        self.delta_y = self.cfg.delta_lum_cd / 200.0
        self.delta_r = self.cfg.delta_ered_320 / 320.0
        self.duv_step = self.cfg.duv_window / max(1, min(self.W, 3))

        self.y_tracker = RingEnvelopeTracker(self.W, self.delta_y)
        self.er_tracker = RingEnvelopeTracker(self.W, self.delta_r)
        self.prev_lin: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None

        # Causal detector state at analysis resolution
        self.win_1s = max(2, int(round(self.fps)))
        self.trans_ring: deque[np.ndarray] = deque(maxlen=self.win_1s)
        self.prev_det_lin: np.ndarray | None = None
        self.prev_det_gray: np.ndarray | None = None
        self.prev_det_edge: np.ndarray | None = None
        self._since_cut = 10**9
        self._cut_gap_n = max(1, int(round(0.5 * self.fps)))
        self.alpha_det: np.ndarray | None = None
        self.gate_hold = 0

        self.layer = DifferentiableCMTEPLayer(self.duv_step, self.delta_r, self.cfg.red_cliff_ratio)
        self.model = model
        if self.model is None and self.cfg.mode in ("safenet_hard", "neural_soft") and self.cfg.ckpt_path:
            m = SafeNetRefiner(residual_gate=self.cfg.residual_gate)
            m.load_state_dict(torch.load(self.cfg.ckpt_path, map_location="cpu", weights_only=True))
            self.model = m.eval()

        self.stats = {"frames": 0, "armed_frames": 0, "cuts": 0, "warped_frames": 0, "post_y_viol_px": 0, "post_er_viol_px": 0}

    def _is_cut(self, gray: np.ndarray) -> bool:
        g = cv2.resize(gray.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        e = cv2.magnitude(gx, gy)
        if self.prev_det_gray is None or self.prev_det_edge is None:
            self.prev_det_gray = g
            self.prev_det_edge = e
            return False
        g0, e0 = self.prev_det_gray, self.prev_det_edge
        self.prev_det_gray = g
        self.prev_det_edge = e
        s0, s1 = float(g0.std()), float(g.std())
        se0, se1 = float(e0.std()), float(e.std())
        if s0 < 8.0 or s1 < 8.0 or se0 < 2.0 or se1 < 2.0:
            self._since_cut += 1
            return False
        ncc = float(np.mean(((g0 - g0.mean()) / s0) * ((g - g.mean()) / s1)))
        encc = float(np.mean(((e0 - e0.mean()) / se0) * ((e - e.mean()) / se1)))
        cut = (ncc < 0.15) and (encc < 0.25) and (self._since_cut >= self._cut_gap_n)
        self._since_cut = 0 if cut else self._since_cut + 1
        return cut

    def _causal_mask(self, rgb_small: np.ndarray) -> np.ndarray:
        lin_s = srgb_to_linear(rgb_small)
        if self.prev_det_lin is None or self.prev_det_lin.shape != lin_s.shape:
            self.prev_det_lin = lin_s
            self.trans_ring.append(np.zeros(lin_s.shape[:2], dtype=np.uint8))
            return np.zeros(lin_s.shape[:2], dtype=bool)

        ys0, ys1 = _linear_y(self.prev_det_lin), _linear_y(lin_s)
        er0, er1 = _linear_ered(self.prev_det_lin), _linear_ered(lin_s)
        dy = np.abs(ys1 - ys0)
        dr = np.abs(er1 - er0)
        dch = np.max(np.abs(lin_s - self.prev_det_lin), axis=2)
        qual_y = (dy >= 0.08) & (np.minimum(ys0, ys1) < 0.80)
        qual_r = dr >= (16.0 / 320.0)
        qual_c = dch >= 0.18
        ev = (qual_y | qual_r | qual_c).astype(np.uint8)
        self.prev_det_lin = lin_s
        self.trans_ring.append(ev)

        cnt = np.zeros_like(ev, dtype=np.uint16)
        for item in self.trans_ring:
            cnt += item
        min_t = self.cfg.freq_gate_min_trans if self.cfg.enable_freq_gate else 2
        raw = cnt >= min_t
        if float(raw.mean()) >= 0.12:
            self.gate_hold = self.win_1s if self.cfg.enable_freq_gate else max(2, int(round(0.25 * self.fps)))
            return raw
        if self.gate_hold > 0:
            self.gate_hold -= 1
            return cnt >= 1
        return np.zeros_like(raw, dtype=bool)

    def _warp_history_if_needed(self, rgb_u8: np.ndarray) -> None:
        if not self.cfg.enable_motion_warp or self.prev_lin is None or self.prev_gray is None:
            return
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        g0 = cv2.resize(self.prev_gray, (max(4, w // 2), max(4, h // 2)), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(gray, (max(4, w // 2), max(4, h // 2)), interpolation=cv2.INTER_AREA)
        if self.cfg.warp_coherence_gate:
            g0f, g1f = g0.astype(np.float32), g1.astype(np.float32)
            g0 = np.clip((g0f - float(g0f.mean())) / max(float(g0f.std()), 8.0) * 40.0 + 128.0, 0.0, 255.0).astype(np.uint8)
            g1 = np.clip((g1f - float(g1f.mean())) / max(float(g1f.std()), 8.0) * 40.0 + 128.0, 0.0, 255.0).astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 2, 13, 2, 5, 1.1, 0)
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        mag = np.hypot(flow[..., 0], flow[..., 1])
        med_mag = float(np.median(mag))
        self.prev_gray = gray
        if med_mag < 0.75 or med_mag > 35.0:
            return
        if self.cfg.warp_coherence_gate:
            mean_mag = float(np.mean(mag))
            coh = float(math.hypot(float(flow[..., 0].mean()), float(flow[..., 1].mean())) / (mean_mag + 1e-6))
            if coh < self.cfg.warp_coherence_thr:
                return
        self.stats["warped_frames"] += 1
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mx = np.clip(xx + flow[..., 0], 0, w - 1)
        my = np.clip(yy + flow[..., 1], 0, h - 1)
        self.prev_lin = cv2.remap(self.prev_lin, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.y_tracker.ring = deque(
            [cv2.remap(r, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for r in self.y_tracker.ring],
            maxlen=self.W,
        )
        self.er_tracker.ring = deque(
            [cv2.remap(r, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for r in self.er_tracker.ring],
            maxlen=self.W,
        )

    @torch.inference_mode()
    def push_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Process one uint8 RGB frame causally and return uint8 RGB output frame."""
        self.stats["frames"] += 1
        h, w = rgb_u8.shape[:2]
        sc = min(1.0, float(self.cfg.short_side) / float(min(h, w)))
        rgb_s = cv2.resize(rgb_u8, (max(2, int(round(w * sc))), max(2, int(round(h * sc)))), interpolation=cv2.INTER_AREA) if sc < 1.0 else rgb_u8
        gray_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY)

        cut = self._is_cut(gray_s)
        mask_s = self._causal_mask(rgb_s)
        lin = srgb_to_linear(rgb_u8)

        if self.prev_lin is None or self.prev_lin.shape != lin.shape or cut:
            if cut:
                self.stats["cuts"] += 1
            self.prev_lin = lin.copy()
            self.prev_gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
            self.y_tracker.reset(_linear_y(lin))
            self.er_tracker.reset(_linear_ered(lin))
            self.alpha_det = np.zeros(mask_s.shape, dtype=np.float32)
            return rgb_u8.copy()

        self._warp_history_if_needed(rgb_u8)

        a = mask_s.astype(np.float32)
        if a.any():
            a = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if self.alpha_det is not None and self.alpha_det.shape == a.shape:
            a = 0.5 * self.alpha_det + 0.5 * a
        self.alpha_det = a
        A = a if a.shape == (h, w) else cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        active = A > 1e-3

        if not active.any():
            self.prev_lin = lin.copy()
            self.y_tracker.append(_linear_y(lin))
            self.er_tracker.append(_linear_ered(lin))
            return rgb_u8.copy()

        self.stats["armed_frames"] += 1
        P = self.prev_lin
        y_lo, y_hi = self.y_tracker.interval(_linear_y(P))
        er_lo, er_hi = self.er_tracker.interval(_linear_ered(P))

        x_t = torch.from_numpy(lin).permute(2, 0, 1).unsqueeze(0)
        p_t = torch.from_numpy(P).permute(2, 0, 1).unsqueeze(0)
        ylo_t = torch.from_numpy(y_lo).unsqueeze(0).unsqueeze(0)
        yhi_t = torch.from_numpy(y_hi).unsqueeze(0).unsqueeze(0)
        elo_t = torch.from_numpy(er_lo).unsqueeze(0).unsqueeze(0)
        ehi_t = torch.from_numpy(er_hi).unsqueeze(0).unsqueeze(0)

        if self.cfg.mode in ("ray", "kkt"):
            use_kkt = self.cfg.mode == "kkt"
            b_t = self.layer(x_t, p_t, ylo_t, yhi_t, elo_t, ehi_t, enable_kkt=use_kkt)
            out_base = b_t.squeeze(0).permute(1, 2, 0).numpy()
            if self.cfg.detail_sigma > 0:
                y_in = _linear_y(lin)
                y_o = _linear_y(out_base)
                blur_in = _fast_gaussian_blur(y_in, self.cfg.detail_sigma)
                blur_o = _fast_gaussian_blur(y_o, self.cfg.detail_sigma)
                tex = np.clip(y_in / np.maximum(blur_in, 1e-4), 0.25, 4.0)
                cand = np.clip(out_base * (blur_o * tex / np.maximum(y_o, 1e-4))[..., None], 0.0, 1.0)
                c_t = torch.from_numpy(cand.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
                det_t = self.layer(c_t, b_t, ylo_t, yhi_t, elo_t, ehi_t, enable_kkt=False)
                out_cand = det_t.squeeze(0).permute(1, 2, 0).numpy()
            else:
                out_cand = out_base
            out_lin = np.where(active[..., None], out_cand, lin)
        else:
            assert self.model is not None, f"SafeNetRefiner model required for mode={self.cfg.mode}"
            out_t, _ = self.model(x_t, p_t, ylo_t, yhi_t, elo_t, ehi_t, hard_safety=(self.cfg.mode == "safenet_hard"))
            out_lin = np.where(active[..., None], out_t.squeeze(0).permute(1, 2, 0).numpy(), lin)

        y_fin = _linear_y(out_lin)
        er_fin = _linear_ered(out_lin)
        self.stats["post_y_viol_px"] += int(np.count_nonzero(active & ((y_fin < y_lo - 1e-4) | (y_fin > y_hi + 1e-4))))
        self.stats["post_er_viol_px"] += int(np.count_nonzero(active & ((er_fin < er_lo - 1e-4) | (er_fin > er_hi + 1e-4))))
        self.prev_lin = out_lin
        self.y_tracker.append(y_fin)
        self.er_tracker.append(er_fin)
        return linear_to_srgb(out_lin)


def filter_video(input_path: str | Path, output_path: str | Path, cfg: FilterConfig | None = None) -> dict:
    """Filter an input video file frame-by-frame with zero frame latency and write output MP4."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    flt = CMTEPVideoFilter(fps, cfg=cfg)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        rgb_out = flt.push_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        writer.write(cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))
    cap.release()
    writer.release()
    return flt.stats
