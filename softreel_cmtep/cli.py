# -*- coding: utf-8 -*-
"""Command-line interface for SoftReel CM-TEP / SafeNet-DiffCMTEP video flash mitigation."""
from __future__ import annotations

import argparse
import json

from .filter import FilterConfig, filter_video


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-frame-latency CM-TEP / SafeNet-DiffCMTEP video flash mitigation.")
    p.add_argument("input_video", help="Path to input video file (.mp4/.mkv/.mov)")
    p.add_argument("output_video", help="Path to filtered output video (.mp4)")
    p.add_argument("--mode", choices=["ray", "kkt", "safenet_hard", "neural_soft"], default="ray")
    p.add_argument("--history-ms", type=float, default=166.6667)
    p.add_argument("--history-frames", type=int, default=None)
    p.add_argument("--delta-lum-cd", type=float, default=16.0)
    p.add_argument("--freq-gate", action="store_true", help="Enable causal 2.5 Hz frequency gate")
    p.add_argument("--motion-warp", action="store_true", help="Enable half-res Farneback optical-flow ring warping")
    p.add_argument("--ckpt", type=str, default=None, help="Path to SafeNetRefiner checkpoint (.pt)")
    args = p.parse_args()

    cfg = FilterConfig(
        mode=args.mode,
        history_ms=args.history_ms,
        history_frames=args.history_frames,
        delta_lum_cd=args.delta_lum_cd,
        enable_freq_gate=args.freq_gate,
        enable_motion_warp=args.motion_warp,
        ckpt_path=args.ckpt,
    )
    stats = filter_video(args.input_video, args.output_video, cfg=cfg)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
