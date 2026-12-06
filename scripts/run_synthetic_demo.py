# -*- coding: utf-8 -*-
"""Quick self-contained demo verifying zero-violation CM-TEP filtering on a synthetic 5 Hz strobe clip."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softreel_cmtep import CMTEPVideoFilter, FilterConfig


def main() -> None:
    h, w, fps = 240, 135, 30.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack([
        70 + 30 * np.sin(xx / 18.0),
        85 + 25 * np.cos(yy / 20.0),
        65 + 30 * np.sin((xx + yy) / 22.0),
    ], axis=-1)
    roi = np.zeros((h, w), dtype=bool)
    roi[24:156, :] = True

    frames = []
    for t in range(90):
        f = bg.copy()
        if 6 <= t < 84:
            if ((t - 6) % 6) < 3:
                f[roi] = np.clip(f[roi] * 0.4 + 210.0, 0, 255)
            else:
                f[roi] = np.clip(f[roi] * 0.2, 0, 255)
        frames.append(f.astype(np.uint8))

    for mode, fg in [("ray", False), ("kkt", True)]:
        flt = CMTEPVideoFilter(fps, FilterConfig(mode=mode, history_frames=5, enable_freq_gate=fg))
        for fr in frames:
            _ = flt.push_rgb(fr)
        print(mode, json.dumps(flt.stats))


if __name__ == "__main__":
    main()
