"""Anomaly detection on facility readings.

The detector learns what normal looks like from an incident-free baseline
period, then watches three things for every later reading:

1. **Level** per sensor: an exponentially weighted moving average (EWMA) of
   the standardised reading. It reacts to slow drifts and sustained shifts
   that no single reading would reveal.
2. **Instability** per sensor: an EWMA of the squared standardised reading.
   It reacts when a signal becomes noisier without changing its average.
3. **Multivariate pattern**: an Isolation Forest over all sensors' level and
   instability statistics, for unusual combinations.

Alert limits are calibrated on the baseline to a target false-alarm rate, so
they adapt to each facility. The first two statistics are standard control
charts and are fully explainable: an alert names the sensor and how far past
its limit it went.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

NON_SENSOR_COLUMNS = ("timestamp", "facility_id")


@dataclass(frozen=True)
class DetectorConfig:
    ewma_lambda: float = 0.2            # weight of the newest reading
    target_false_alarm_rate: float = 0.001
    margin: float = 1.25                # safety factor on the calibrated limits
    clip: float = 4.0                   # standardised readings are capped here, so one glitch cannot dominate
    use_isolation_forest: bool = True
    random_state: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.ewma_lambda <= 1:
            raise ValueError("ewma_lambda must be in (0, 1]")
        if not 0 < self.target_false_alarm_rate < 0.5:
            raise ValueError("target_false_alarm_rate must be in (0, 0.5)")
        if self.margin < 1:
            raise ValueError("margin must be at least 1")


def sensor_columns(frame: pd.DataFrame) -> list[str]:
    columns = [c for c in frame.columns if c not in NON_SENSOR_COLUMNS]
    non_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if non_numeric:
        raise ValueError(f"non-numeric sensor column(s): {', '.join(non_numeric)}")
    if not columns:
        raise ValueError("no sensor columns found")
    return columns


def _ewma(values: np.ndarray, lam: float, start: np.ndarray) -> np.ndarray:
    out = np.empty_like(values)
    state = start.astype(float).copy()
    for i in range(len(values)):
        state = lam * values[i] + (1 - lam) * state
        out[i] = state
    return out


class EarlyWarningDetector:
    """Fit on a baseline for ONE facility, then score that facility's readings."""

    MIN_BASELINE = 100

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.sensors: list[str] = []

    # ------------------------------------------------------------ internals

    def _standardise(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.sensors].to_numpy(dtype=float)
        hours = pd.to_datetime(frame["timestamp"]).dt.hour.to_numpy()
        z = (values - self._centre[hours]) / self._scale
        z = np.where(np.isnan(z), 0.0, z)            # a missing reading carries no evidence
        return np.clip(z, -self.config.clip, self.config.clip)

    def _statistics(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lam = self.config.ewma_lambda
        level = _ewma(z, lam, np.zeros(z.shape[1]))
        instability = _ewma(z**2, lam, np.ones(z.shape[1]))
        return level, instability

    def _features(self, level: np.ndarray, instability: np.ndarray) -> np.ndarray:
        return np.hstack([level, np.sqrt(instability)])

    # --------------------------------------------------------------- public

    def fit(self, baseline: pd.DataFrame) -> "EarlyWarningDetector":
        """Learn normal behaviour from incident-free readings, oldest first."""
        if "timestamp" not in baseline.columns:
            raise ValueError("readings need a 'timestamp' column")
        if len(baseline) < self.MIN_BASELINE:
            raise ValueError(f"baseline has {len(baseline)} readings; at least {self.MIN_BASELINE} are needed")
        self.sensors = sensor_columns(baseline)
        values = baseline[self.sensors].to_numpy(dtype=float)
        hours = pd.to_datetime(baseline["timestamp"]).dt.hour.to_numpy()

        # Remove the daily cycle when the baseline covers every hour of the day several times.
        overall = np.nanmedian(values, axis=0)
        self._centre = np.tile(overall, (24, 1))
        if all((hours == h).sum() >= 5 for h in range(24)):
            for h in range(24):
                self._centre[h] = np.nanmedian(values[hours == h], axis=0)
        self._centre = np.where(np.isnan(self._centre), 0.0, self._centre)

        residual = values - self._centre[hours]
        mad = np.nanmedian(np.abs(residual - np.nanmedian(residual, axis=0)), axis=0) * 1.4826
        spread = np.where(mad > 0, mad, np.nanstd(residual, axis=0))
        self._scale = np.where((spread > 0) & np.isfinite(spread), spread, 1.0)

        level, instability = self._statistics(self._standardise(baseline))
        warm_up = min(int(3 / self.config.ewma_lambda), len(baseline) // 4)
        level, instability = level[warm_up:], instability[warm_up:]
        q = 1 - self.config.target_false_alarm_rate
        margin = self.config.margin
        self.level_limit = np.maximum(np.quantile(np.abs(level), q, axis=0) * margin, 1e-9)
        self.instability_limit = np.maximum(np.quantile(instability, q, axis=0) * margin, 1e-9)

        self._forest = None
        if self.config.use_isolation_forest:
            features = self._features(level, instability)
            self._forest = IsolationForest(n_estimators=200, random_state=self.config.random_state).fit(features)
            scores = -self._forest.score_samples(features)
            top, middle = np.quantile(scores, q), np.median(scores)
            self._forest_floor = middle
            self._forest_span = max((top - middle) * margin, 1e-9)
        return self

    def score(self, readings: pd.DataFrame) -> pd.DataFrame:
        """Score readings (oldest first, normally the baseline followed by new data).

        Returns one row per reading: ``score`` (1.0 = at the alert limit),
        whether it is ``flagged``, the ``signal`` that drove the score, its
        ``kind`` and the list of sensors past their own limit.
        """
        if not self.sensors:
            raise RuntimeError("call fit() first")
        missing = [s for s in self.sensors if s not in readings.columns]
        if missing:
            raise ValueError(f"readings lack sensor column(s): {', '.join(missing)}")

        level, instability = self._statistics(self._standardise(readings))
        level_ratio = np.abs(level) / self.level_limit
        instability_ratio = instability / self.instability_limit
        sensor_ratio = np.maximum(level_ratio, instability_ratio)
        best = sensor_ratio.argmax(axis=1)
        rows = np.arange(len(readings))
        univariate = sensor_ratio[rows, best]

        multivariate = np.zeros(len(readings))
        if self._forest is not None:
            raw = -self._forest.score_samples(self._features(level, instability))
            multivariate = np.clip((raw - self._forest_floor) / self._forest_span, 0, None)

        score = np.maximum(univariate, multivariate)
        kind = np.where(level_ratio[rows, best] >= instability_ratio[rows, best], "level shift", "instability")
        kind = np.where(multivariate > univariate, "multivariate pattern", kind)
        direction = np.where(level[rows, best] >= 0, "above", "below")
        over = [
            "; ".join(self.sensors[j] for j in np.flatnonzero(sensor_ratio[i] >= 1.0))
            for i in range(len(readings))
        ]
        return pd.DataFrame({
            "timestamp": pd.to_datetime(readings["timestamp"]).to_numpy(),
            "score": score,
            "flagged": score >= 1.0,
            "signal": [self.sensors[j] for j in best],
            "kind": kind,
            "direction": direction,
            "sensors_over_limit": over,
        })
