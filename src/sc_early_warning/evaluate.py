"""Score alerts against labelled incidents."""

from __future__ import annotations

import pandas as pd


def evaluate_alerts(
    alerts: pd.DataFrame,
    incidents: pd.DataFrame,
    *,
    monitored_facility_days: float | None = None,
    horizon_hours: float = 72,
    aftermath_hours: float = 24,
) -> dict:
    """How many incidents were warned of in advance, how early, and at what cost.

    * An incident counts as **warned** when an alert was raised at the same
      facility within ``horizon_hours`` before it. Lead time is measured from
      the moment the alert was raised.
    * An alert raised during an incident or its aftermath is **late**: it is
      correct but gave no warning, so it earns no credit and is not a false alarm.
    * Every other alert is a **false alarm**.
    """
    alerts = alerts.copy()
    incidents = incidents.copy()
    alerts["raised_at"] = pd.to_datetime(alerts["raised_at"])
    incidents["incident_time"] = pd.to_datetime(incidents["incident_time"])
    horizon = pd.Timedelta(hours=horizon_hours)
    aftermath = pd.Timedelta(hours=aftermath_hours)

    alert_class = {alert_id: "false_alarm" for alert_id in alerts["alert_id"]}
    rows = []
    for incident in incidents.itertuples(index=False):
        same = alerts[alerts["facility_id"] == incident.facility_id]
        early = same[(same["raised_at"] >= incident.incident_time - horizon)
                     & (same["raised_at"] < incident.incident_time)]
        late = same[(same["raised_at"] >= incident.incident_time)
                    & (same["raised_at"] <= incident.incident_time + aftermath)]
        for alert_id in early["alert_id"]:
            alert_class[alert_id] = "early_warning"
        for alert_id in late["alert_id"]:
            if alert_class[alert_id] != "early_warning":
                alert_class[alert_id] = "late"
        lead = None
        if len(early):
            lead = (incident.incident_time - early["raised_at"].min()).total_seconds() / 3600
        rows.append({"incident_id": incident.incident_id, "facility_id": incident.facility_id,
                     "incident_type": incident.incident_type, "warned": bool(len(early)),
                     "lead_time_hours": lead})

    detail = pd.DataFrame(rows, columns=["incident_id", "facility_id", "incident_type", "warned", "lead_time_hours"])
    counts = pd.Series(alert_class, dtype=object).value_counts()
    n_early, n_late = int(counts.get("early_warning", 0)), int(counts.get("late", 0))
    n_false = int(counts.get("false_alarm", 0))
    n_incidents, n_warned = len(detail), int(detail["warned"].sum())
    leads = detail["lead_time_hours"].dropna()
    by_type = {
        kind: {"incidents": int(len(g)), "warned": int(g["warned"].sum()),
               "median_lead_time_hours": None if g["lead_time_hours"].dropna().empty
               else float(g["lead_time_hours"].median())}
        for kind, g in detail.groupby("incident_type")
    }
    return {
        "incidents": n_incidents,
        "warned": n_warned,
        "recall": round(n_warned / n_incidents, 3) if n_incidents else None,
        "median_lead_time_hours": None if leads.empty else float(leads.median()),
        "alerts": int(len(alerts)),
        "early_warning_alerts": n_early,
        "late_alerts": n_late,
        "false_alarms": n_false,
        "precision": round(n_early / (n_early + n_false), 3) if (n_early + n_false) else None,
        "false_alarms_per_30_facility_days": None if not monitored_facility_days
        else round(n_false / monitored_facility_days * 30, 2),
        "by_incident_type": by_type,
        "alert_classes": alert_class,
        "incident_detail": detail,
    }
