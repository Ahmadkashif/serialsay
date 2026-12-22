"""Rebuild the plots and REPORT.md from saved results. Written last, from real runs."""
from __future__ import annotations

import numpy as np


def clipping_rows(trials: list[dict]) -> list[dict]:
    """One row per encoder and clip setting, over the seeds."""
    rows, groups = [], {}
    for t in trials:
        groups.setdefault((t["encoder"], t["clip"]), []).append(t)
    for (encoder, clip), runs in groups.items():
        settled = [np.array(t["loss"][len(t["loss"]) // 4:]) for t in runs]
        rows.append({"encoder": encoder, "clip": clip, "seeds": len(runs),
                     "ends": ", ".join(f"{np.mean(t['loss'][-50:]):.2f}" for t in runs),
                     "gradient": max(max(t["gradient"][20:]) for t in runs),
                     "jump": max(float(np.diff(s).max()) for s in settled),
                     "cers": ", ".join("diverged" if t["cer"] is None else f"{100 * t['cer']:.0f}%" for t in runs)})
    return rows
