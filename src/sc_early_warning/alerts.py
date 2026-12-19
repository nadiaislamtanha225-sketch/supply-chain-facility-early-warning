"""Turn flagged readings into supply-chain early-warning alerts.

A facility anomaly matters to a buyer only through what it puts at risk, so
every alert is joined to the facility's place in the supply chain: its stage,
the products it makes, the share of supply that depends on it and the
downstream sectors it feeds.
"""

from __future__ import annotations

import pandas as pd

from .detect import DetectorConfig, EarlyWarningDetector
from .simulate import GROUP_TO_CAUSE, SENSORS

ALERT_COLUMNS = [
    "alert_id", "facility_id", "raised_at", "ended_at", "score_when_raised", "peak_score", "severity", "signal",
    "kind", "direction", "sensors_over_limit", "signal_group", "likely_cause_category",
    "supply_chain_stage", "products_at_risk", "share_of_supply_pct", "downstream_sectors", "message",
]

FACILITY_COLUMNS = ["facility_id", "supply_chain_stage", "products", "share_of_supply_pct", "downstream_sectors"]


def severity(peak_score: float) -> str:
    """advisory: just past the limit; warning: 1.5x; critical: 3x or more."""
    if peak_score >= 3.0:
        return "critical"
    if peak_score >= 1.5:
        return "warning"
    return "advisory"


def signal_group(sensor: str, sensor_groups: dict[str, str] | None = None) -> str:
    groups = sensor_groups or {name: spec[0] for name, spec in SENSORS.items()}
    return groups.get(sensor, "unknown")


def _label(value: str) -> str:
    if value == "assembly_test_packaging":
        return "assembly, test and packaging"
    return str(value).replace("_", " ")


def episodes(scored: pd.DataFrame, *, persistence: int = 3, cooldown: int = 6) -> list[dict]:
    """Group flagged readings into alert episodes.

    An alert is raised only after ``persistence`` consecutive flagged
    readings, and ``raised_at`` is the time of that reading: the moment a
    live system could actually have warned. The episode ends after
    ``cooldown`` consecutive readings back under the limit. The signal, its
    kind and direction describe what was seen when the alert was raised (the
    early sign), while ``peak_score`` is the highest score of the episode.
    """
    if persistence < 1 or cooldown < 1:
        raise ValueError("persistence and cooldown must be at least 1")
    found, run, quiet, current = [], 0, 0, None
    for row in scored.itertuples(index=False):
        if row.flagged:
            run, quiet = run + 1, 0
            if current is None and run >= persistence:
                current = {"raised_at": row.timestamp, "ended_at": row.timestamp,
                           "score_when_raised": row.score, "peak_score": row.score,
                           "signal": row.signal, "kind": row.kind, "direction": row.direction,
                           "over": set(filter(None, row.sensors_over_limit.split("; ")))}
            elif current is not None:
                current["ended_at"] = row.timestamp
                current["over"].update(filter(None, row.sensors_over_limit.split("; ")))
                current["peak_score"] = max(current["peak_score"], row.score)
        else:
            run, quiet = 0, quiet + 1
            if current is not None and quiet >= cooldown:
                found.append(current)
                current = None
    if current is not None:
        found.append(current)
    return found


def _message(alert: dict) -> str:
    share = alert["share_of_supply_pct"]
    share_text = "" if pd.isna(share) else f", {share:g}% of supply"
    where = f" {alert['direction']} normal" if alert["kind"] == "level shift" else ""
    return (
        f"Supply-chain early warning ({alert['severity']}): {alert['facility_id']} "
        f"[{_label(alert['supply_chain_stage'])}] shows {alert['kind']} in {alert['signal']}{where}, "
        f"peaking at {alert['peak_score']:.1f}x the alert limit. Likely risk: {_label(alert['likely_cause_category'])}. "
        f"Supply at risk: {alert['products_at_risk'] or 'not specified'}{share_text}."
    )


def detect_alerts(
    readings: pd.DataFrame,
    facilities: pd.DataFrame | None = None,
    *,
    baseline_days: float = 30,
    config: DetectorConfig | None = None,
    persistence: int = 3,
    cooldown: int = 6,
    sensor_groups: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Fit one detector per facility on its first ``baseline_days`` and return all alerts.

    ``readings`` needs ``timestamp``, ``facility_id`` and one numeric column
    per sensor. ``facilities`` supplies the supply-chain context; facilities
    missing from it still raise alerts, with that context left blank.
    """
    for column in ("timestamp", "facility_id"):
        if column not in readings.columns:
            raise ValueError(f"readings need a '{column}' column")
    readings = readings.copy()
    readings["timestamp"] = pd.to_datetime(readings["timestamp"])
    context = {}
    if facilities is not None:
        missing = [c for c in FACILITY_COLUMNS if c not in facilities.columns]
        if missing:
            raise ValueError(f"facilities table lacks column(s): {', '.join(missing)}")
        context = facilities.set_index("facility_id").to_dict("index")

    rows = []
    for facility_id, group in readings.groupby("facility_id", sort=True):
        group = group.sort_values("timestamp").drop(columns="facility_id")
        cutoff = group["timestamp"].iloc[0] + pd.Timedelta(days=baseline_days)
        baseline = group[group["timestamp"] < cutoff]
        if len(baseline) == len(group):
            raise ValueError(f"{facility_id}: no readings after the {baseline_days}-day baseline")
        detector = EarlyWarningDetector(config).fit(baseline)
        scored = detector.score(group)
        scored = scored[scored["timestamp"] >= cutoff]
        info = context.get(facility_id, {})
        for n, ep in enumerate(episodes(scored, persistence=persistence, cooldown=cooldown), start=1):
            group_name = signal_group(ep["signal"], sensor_groups)
            alert = {
                "alert_id": f"{facility_id}-A{n}",
                "facility_id": facility_id,
                "raised_at": ep["raised_at"],
                "ended_at": ep["ended_at"],
                "score_when_raised": round(float(ep["score_when_raised"]), 2),
                "peak_score": round(float(ep["peak_score"]), 2),
                "severity": severity(ep["peak_score"]),
                "signal": ep["signal"],
                "kind": ep["kind"],
                "direction": ep["direction"],
                "sensors_over_limit": "; ".join(sorted(ep["over"])),
                "signal_group": group_name,
                "likely_cause_category": GROUP_TO_CAUSE.get(group_name, "other"),
                "supply_chain_stage": info.get("supply_chain_stage", "unknown"),
                "products_at_risk": info.get("products", ""),
                "share_of_supply_pct": info.get("share_of_supply_pct", float("nan")),
                "downstream_sectors": info.get("downstream_sectors", ""),
            }
            alert["message"] = _message(alert)
            rows.append(alert)
    alerts = pd.DataFrame(rows, columns=ALERT_COLUMNS)
    return alerts.sort_values(["raised_at", "facility_id"], ignore_index=True)
