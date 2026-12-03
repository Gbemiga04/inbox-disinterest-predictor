"""Decision-threshold presets for the live model (dashboard + Chrome extension).

The live model outputs P(uninterested). Flagging a sender when that probability
is above a threshold t trades two things against each other:
  - interested senders left alone   (recall on "interested")
  - uninterested senders flagged    (recall on "uninterested")
Report 4, Figure 2 showed the whole curve; this module recomputes it from the
current labels so the presets stay right as labels are added.

The curve is built from out-of-fold predictions (5-fold CV, same splits as
train_models.py), so no sender is scored by a model that saw its label. The
thresholds are still *chosen* on those same predictions, so the quoted
trade-offs are slightly optimistic -- the UI says so.
"""

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = 0.5
# The setting the UI starts on. For an unsubscribe tool, wrongly flagging a
# sender I care about is the costlier mistake, so start on "protect 90%".
DEFAULT_PRESET = "protect90"
PROTECT_TARGET = 0.90          # "protect 90% of interested senders"
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def operating_curve(y_true, proba_uninterested) -> pd.DataFrame:
    """One row per threshold: share of interested kept / uninterested flagged."""
    y = np.asarray(y_true)
    p = np.asarray(proba_uninterested)
    interested, uninterested = y == 0, y == 1
    rows = []
    for t in GRID:
        flagged = p > t
        rows.append({
            "threshold": float(t),
            "recall_interested": float((~flagged[interested]).mean()) if interested.any() else float("nan"),
            "share_uninterested_flagged": float(flagged[uninterested].mean()) if uninterested.any() else float("nan"),
        })
    return pd.DataFrame(rows)


def point_at(curve: pd.DataFrame, threshold: float) -> dict:
    return curve.iloc[(curve["threshold"] - threshold).abs().argmin()].to_dict()


def protect_threshold(curve: pd.DataFrame, target: float = PROTECT_TARGET) -> float | None:
    """Lowest threshold (= most uninterested senders flagged) that still keeps
    at least `target` of interested senders."""
    ok = curve[curve["recall_interested"] >= target]
    return float(ok["threshold"].min()) if len(ok) else None


def presets(curve: pd.DataFrame) -> list[dict]:
    out = [{
        "id": "default",
        "name": "Default",
        "threshold": DEFAULT_THRESHOLD,
        **{k: v for k, v in point_at(curve, DEFAULT_THRESHOLD).items() if k != "threshold"},
    }]
    t90 = protect_threshold(curve)
    if t90 is not None:
        out.append({
            "id": "protect90",
            "name": f"Protect {PROTECT_TARGET:.0%} of interested",
            "threshold": t90,
            **{k: v for k, v in point_at(curve, t90).items() if k != "threshold"},
        })
    return out


def clamp_threshold(value, fallback: float = DEFAULT_THRESHOLD) -> float:
    try:
        t = float(value)
    except (TypeError, ValueError):
        return fallback
    if not np.isfinite(t):
        return fallback
    return float(min(max(t, GRID[0]), GRID[-1]))


def resolve(value, preset_list: list[dict]) -> tuple[float, str]:
    """Turn a request value (a preset id, a number, or nothing) into
    (threshold, preset_id or "custom")."""
    by_id = {p["id"]: p for p in preset_list}
    if value in (None, ""):
        value = DEFAULT_PRESET if DEFAULT_PRESET in by_id else "default"
    if value in by_id:
        return by_id[value]["threshold"], value
    t = clamp_threshold(value)
    for p in preset_list:
        if abs(p["threshold"] - t) < 1e-9:
            return t, p["id"]
    return t, "custom"
