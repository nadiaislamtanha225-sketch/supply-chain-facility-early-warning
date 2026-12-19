"""Adapter for the public UCI SECOM dataset (real semiconductor process data).

SECOM holds 1,567 production runs with 590 anonymous sensor measurements each
and a pass/fail quality label. It is not a time series from one facility, so
the control-chart detector does not apply; instead this module asks a simpler
question that matters to the supply chain: can unusual sensor patterns flag
the runs that go on to fail the quality check, before the output ships?

The dataset is not bundled. Download ``secom.data`` and ``secom_labels.data``
from the UCI Machine Learning Repository (search "SECOM") and pass their paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score


def load_secom(data_path: str | Path, labels_path: str | Path) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Return ``(measurements, failed, timestamps)`` sorted by time."""
    values = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN"]).to_numpy(dtype=float)
    labels = pd.read_csv(labels_path, sep=r"\s+", header=None, quotechar='"', names=["label", "time"])
    if len(values) != len(labels):
        raise ValueError(f"{len(values)} measurement rows but {len(labels)} labels")
    if not set(labels["label"].unique()) <= {-1, 1}:
        raise ValueError("labels must be -1 (pass) or 1 (fail)")
    times = pd.to_datetime(labels["time"], format="%d/%m/%Y %H:%M:%S")
    order = np.argsort(times.to_numpy(), kind="stable")
    return values[order], (labels["label"].to_numpy()[order] == 1), times.iloc[order].reset_index(drop=True)


def screen_secom(values: np.ndarray, failed: np.ndarray, *, reference_fraction: float = 0.5,
                 max_missing: float = 0.5, random_state: int = 0) -> dict:
    """Unsupervised screening, evaluated honestly.

    The detector is fitted on the earliest ``reference_fraction`` of runs
    WITHOUT using their labels, then scores the later runs. Labels are used
    only to measure the result (ROC AUC: 0.5 is chance, 1.0 is perfect).
    """
    if not 0.1 <= reference_fraction <= 0.9:
        raise ValueError("reference_fraction must be between 0.1 and 0.9")
    split = int(len(values) * reference_fraction)
    reference, later, later_failed = values[:split], values[split:], failed[split:]
    if later_failed.all() or not later_failed.any():
        raise ValueError("the evaluation part needs both passing and failing runs")

    missing_share = np.isnan(reference).mean(axis=0)
    filled = np.where(missing_share[None, :] < 1, reference, 0.0)   # empty columns become constant, then dropped
    centre = np.nanmedian(filled, axis=0)
    spread = np.nanmedian(np.abs(filled - centre), axis=0) * 1.4826
    keep = (missing_share <= max_missing) & (spread > 0) & np.isfinite(spread)
    if not keep.any():
        raise ValueError("no usable sensor columns after removing constant and mostly-missing ones")

    def prepare(block: np.ndarray) -> np.ndarray:
        z = (block[:, keep] - centre[keep]) / spread[keep]
        return np.clip(np.where(np.isnan(z), 0.0, z), -10, 10)

    forest = IsolationForest(n_estimators=300, random_state=random_state).fit(prepare(reference))
    scores = -forest.score_samples(prepare(later))
    top = max(1, int(round(len(scores) * 0.1)))
    flagged = np.argsort(scores)[::-1][:top]
    return {
        "runs": int(len(values)),
        "sensors_used": int(keep.sum()),
        "sensors_total": int(values.shape[1]),
        "reference_runs": int(split),
        "evaluated_runs": int(len(later)),
        "failures_in_evaluated_runs": int(later_failed.sum()),
        "base_failure_rate": round(float(later_failed.mean()), 4),
        "roc_auc": round(float(roc_auc_score(later_failed, scores)), 3),
        "failure_rate_in_top_10pct_flagged": round(float(later_failed[flagged].mean()), 4),
    }
