# -*- coding: utf-8 -*-
"""Standalone Core Implementation of SafeNet-DiffCMTEP (zero external local path dependencies).

Provides:
  - sRGB piecewise EOTF / OETF utilities
  - DifferentiableCMTEPLayer (PyTorch exact KKT-polytope + closed-form feasibility retraction)
  - SafeNetRefiner (~46k-param residual perceptual refiner coupled with DifferentiableCMTEPLayer)
  - RingEnvelopeTracker (exact integer W_frames luminance & E_red ring-envelope with infeasible fallback)
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn

WY_RGB = (0.2126, 0.7152, 0.0722)
WY_NORM2 = 0.2126 ** 2 + 0.7152 ** 2 + 0.0722 ** 2
WR_NORM2 = 3.0


def srgb_to_linear(u8_rgb: np.ndarray) -> np.ndarray:
    """Piecewise IEC 61966-2-1 sRGB EOTF: uint8 [0, 255] -> float32 [0, 1]."""
    x = u8_rgb.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin_rgb: np.ndarray) -> np.ndarray:
    """Piecewise IEC 61966-2-1 sRGB OETF: float32 [0, 1] -> uint8 [0, 255]."""
    x = np.clip(lin_rgb, 0.0, 1.0).astype(np.float32)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
    return np.rint(np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)


def exact_window_frames(fps: float, history_ms: float = 166.6667, history_frames: int | None = None) -> int:
    """Return exact integer causal window length W without float-rounding overshoot."""
    if history_frames is not None:
        return max(1, int(history_frames))
    return max(1, int(math.ceil(float(fps) * float(history_ms) / 1000.0 - 1e-4)))


class RingEnvelopeTracker:
    """Exact W-frame causal FIFO min/max ring-envelope with bounded-rate infeasible onset fallback."""

    def __init__(self, W: int, delta: float):
        self.W = max(1, int(W))
        self.delta = float(delta)
        self.ring: deque[np.ndarray] = deque(maxlen=self.W)

    def reset(self, init_val: np.ndarray) -> None:
        self.ring.clear()
        self.ring.append(init_val.astype(np.float32).copy())

    def append(self, val: np.ndarray) -> None:
        self.ring.append(val.astype(np.float32).copy())

    def interval(self, prev_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.ring:
            return np.zeros_like(prev_val, dtype=np.float32), np.ones_like(prev_val, dtype=np.float32)
        lmin = self.ring[0].copy()
        lmax = self.ring[0].copy()
        for r in list(self.ring)[1:]:
            np.minimum(lmin, r, out=lmin)
            np.maximum(lmax, r, out=lmax)
        lo = lmax - self.delta
        hi = lmin + self.delta
        infeas = (lo > hi) | (prev_val < lo) | (prev_val > hi)
        if infeas.any():
            step = self.delta / float(self.W)
            lo = np.where(infeas, prev_val - step, lo)
            hi = np.where(infeas, prev_val + step, hi)
        return np.clip(lo, 0.0, 1.0).astype(np.float32), np.clip(hi, 0.0, 1.0).astype(np.float32)


class DifferentiableCMTEPLayer(nn.Module):
    """Differentiable KKT-Polytope + Exact Closed-Form Retraction Safety Layer ([B, 3, H, W] linear RGB)."""

    def __init__(self, duv_step: float = 0.16 / 3.0, delta_r: float = 15.0 / 320.0, cliff_ratio: float = 4.6):
        super().__init__()
        self.duv_step = float(duv_step)
        self.delta_r = float(delta_r)
        self.cliff_ratio = float(cliff_ratio)
        self.register_buffer("wy", torch.tensor(WY_RGB, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("wr", torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32).view(1, 3, 1, 1))

    @staticmethod
    def lum(x: torch.Tensor) -> torch.Tensor:
        return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]

    @staticmethod
    def ered_signed(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0:1] - x[:, 1:2] - x[:, 2:3]

    def exact_duv_k(self, P: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        pr, pg, pb = P[:, 0:1], P[:, 1:2], P[:, 2:3]
        dr, dg, db = d[:, 0:1], d[:, 1:2], d[:, 2:3]
        X0 = 0.4124 * pr + 0.3576 * pg + 0.1805 * pb
        Y0 = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb
        Z0 = 0.0193 * pr + 0.1192 * pg + 0.9505 * pb
        X1 = 0.4124 * dr + 0.3576 * dg + 0.1805 * db
        Y1 = 0.2126 * dr + 0.7152 * dg + 0.0722 * db
        Z1 = 0.0193 * dr + 0.1192 * dg + 0.9505 * db
        a0, a1 = 4.0 * X0, 4.0 * X1
        b0, b1 = 9.0 * Y0, 9.0 * Y1
        d0 = X0 + 15.0 * Y0 + 3.0 * Z0 + 1e-6
        d1 = X1 + 15.0 * Y1 + 3.0 * Z1
        C = torch.sqrt((a1 * d0 - a0 * d1) ** 2 + (b1 * d0 - b0 * d1) ** 2 + 1e-12)
        num = self.duv_step * (d0 ** 2)
        den = C - self.duv_step * d0 * d1
        need = (d0 >= 0.015) & (den > num) & (den > 1e-7)
        k_val = torch.clamp(num / torch.clamp(den, min=1e-7), 0.0, 1.0)
        return torch.where(need, k_val, torch.ones_like(k_val))

    @staticmethod
    def exact_ered_k(e0: torch.Tensor, e1: torch.Tensor, er_lo: torch.Tensor, er_hi: torch.Tensor) -> torch.Tensor:
        E1 = torch.clamp(e1, min=0.0)
        de = e1 - e0
        k_up = torch.where(
            (E1 > er_hi + 1e-6) & (de > 1e-6),
            torch.clamp((er_hi - e0) / torch.clamp(de, min=1e-6), 0.0, 1.0),
            torch.ones_like(e0),
        )
        k_dn = torch.where(
            (E1 < er_lo - 1e-6) & (de < -1e-6),
            torch.clamp((er_lo - e0) / torch.clamp(de, max=-1e-6), 0.0, 1.0),
            torch.ones_like(e0),
        )
        return torch.minimum(k_up, k_dn)

    def forward(
        self,
        x_cand: torch.Tensor,
        P: torch.Tensor,
        y_lo: torch.Tensor,
        y_hi: torch.Tensor,
        er_lo: torch.Tensor,
        er_hi: torch.Tensor,
        enable_kkt: bool = True,
        enable_cliff: bool = True,
    ) -> torch.Tensor:
        x = torch.clamp(x_cand, 0.0, 1.0)
        if enable_kkt:
            for _ in range(2):
                yx = self.lum(x)
                dy = torch.clamp(yx, y_lo, y_hi) - yx
                x = torch.clamp(x + (dy / WY_NORM2) * self.wy, 0.0, 1.0)
                ex = self.ered_signed(x)
                Ex = torch.clamp(ex, min=0.0)
                need_r = (Ex > er_hi + 1e-6) | ((Ex < er_lo - 1e-6) & (er_lo > 1e-6))
                de = torch.clamp(Ex, er_lo, er_hi) - ex
                x = torch.where(need_r, torch.clamp(x + (de / WR_NORM2) * self.wr, 0.0, 1.0), x)

        d = x - P
        py, xy = self.lum(P), self.lum(x)
        dY = xy - py
        yc = torch.clamp(xy, y_lo, y_hi)
        ky = torch.where(
            dY.abs() > 1e-6,
            torch.clamp((yc - py) / torch.where(dY.abs() > 1e-6, dY, torch.ones_like(dY)), 0.0, 1.0),
            torch.ones_like(py),
        )
        kc = self.exact_duv_k(P, d)
        e0, e1 = self.ered_signed(P), self.ered_signed(x)
        k_red = self.exact_ered_k(e0, e1, er_lo, er_hi)

        if enable_cliff:
            cs = self.cliff_ratio
            g0 = P[:, 0:1] - cs * (P[:, 1:2] + P[:, 2:3])
            g1 = x[:, 0:1] - cs * (x[:, 1:2] + x[:, 2:3])
            # Exact EA IRIS 0.80 boundary (R - 4*(G+B) = 0) closes the [0.80, 0.8214) transition band
            gi0 = P[:, 0:1] - 4.0 * (P[:, 1:2] + P[:, 2:3])
            gi1 = x[:, 0:1] - 4.0 * (x[:, 1:2] + x[:, 2:3])
            er_max_ring = er_lo + self.delta_r
            high_er = torch.maximum(torch.clamp(e0, min=0.0), er_max_ring) > self.delta_r
            exit_safe = (g0 >= 0.0) & (g1 < 0.0) & high_er
            k_exit_safe = torch.where(exit_safe, torch.clamp(g0 / torch.clamp(g0 - g1, min=1e-6), 0.0, 1.0), torch.ones_like(g0))
            exit_iris = (gi0 >= 0.0) & (gi1 < 0.0) & high_er
            k_exit_iris = torch.where(exit_iris, torch.clamp(gi0 / torch.clamp(gi0 - gi1, min=1e-6), 0.0, 1.0), torch.ones_like(gi0))
            eps_g = 0.005
            enter_safe = (g0 < -eps_g) & (g1 > -eps_g) & (torch.clamp(e1, min=0.0) > self.delta_r)
            k_enter_safe = torch.where(enter_safe, torch.clamp((-eps_g - g0) / torch.clamp(g1 - g0, min=1e-6), 0.0, 1.0), torch.ones_like(g0))
            enter_iris = (gi0 < -eps_g) & (gi1 > -eps_g) & (torch.clamp(e1, min=0.0) > self.delta_r)
            k_enter_iris = torch.where(enter_iris, torch.clamp((-eps_g - gi0) / torch.clamp(gi1 - gi0, min=1e-6), 0.0, 1.0), torch.ones_like(gi0))
            k_exit = torch.minimum(k_exit_safe, k_exit_iris)
            k_enter = torch.minimum(k_enter_safe, k_enter_iris)
            k_red = torch.minimum(k_red, torch.minimum(k_exit, k_enter))

        k_all = torch.minimum(torch.minimum(ky, kc), k_red)
        return torch.clamp(P + k_all * d, 0.0, 1.0)


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(4, ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class SafeNetRefiner(nn.Module):
    """~46k-param residual perceptual refiner coupled with DifferentiableCMTEPLayer."""

    def __init__(self, ch: int = 28, residual_gate: bool = True):
        super().__init__()
        self.residual_gate = bool(residual_gate)
        self.head = nn.Sequential(nn.Conv2d(10, ch, 3, padding=1), nn.GELU())
        self.body = nn.Sequential(_ResBlock(ch), _ResBlock(ch), _ResBlock(ch))
        self.tail = nn.Conv2d(ch, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
        self.safety_layer = DifferentiableCMTEPLayer()

    def forward(
        self,
        x_in: torch.Tensor,
        P: torch.Tensor,
        y_lo: torch.Tensor,
        y_hi: torch.Tensor,
        er_lo: torch.Tensor,
        er_hi: torch.Tensor,
        hard_safety: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            b_kkt = self.safety_layer(x_in, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True)
        inp = torch.cat([x_in, b_kkt, x_in - b_kkt, y_hi - y_lo], dim=1)
        delta = 0.5 * torch.tanh(self.tail(self.body(self.head(inp))))
        if self.residual_gate:
            act = ((x_in - b_kkt).abs().mean(dim=1, keepdim=True) / 0.015).clamp(0.0, 1.0)
            delta = delta * act
        cand = torch.clamp(b_kkt + delta, 0.0, 1.0)
        out = self.safety_layer(cand, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True) if hard_safety else cand
        return out, b_kkt
