from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sc_early_warning import (
    INCIDENT_TYPES,
    SENSORS,
    DetectorConfig,
    EarlyWarningDetector,
    detect_alerts,
    episodes,
    evaluate_alerts,
    severity,
    simulate,
)
from sc_early_warning.cli import main
from sc_early_warning.secom import load_secom, screen_secom


def normal_readings(hours: int = 24 * 40, seed: int = 0) -> pd.DataFrame:
    """Incident-free readings for one facility: two sensors with noise and a daily cycle."""
    rng = np.random.default_rng(seed)
    stamps = pd.date_range("2026-01-01", periods=hours, freq="h")
    cycle = np.sin(2 * np.pi * stamps.hour.to_numpy() / 24)
    return pd.DataFrame({
        "timestamp": stamps,
        "temp_c": 40 + 2 * cycle + rng.normal(0, 0.5, hours),
        "pressure_bar": 7 + rng.normal(0, 0.03, hours),
    })


# ------------------------------------------------------------- simulation


def test_simulation_is_reproducible_and_labelled():
    a, b = simulate(days=90, seed=3), simulate(days=90, seed=3)
    pd.testing.assert_frame_equal(a.readings, b.readings)
    assert not a.readings.equals(simulate(days=90, seed=4).readings)
    assert list(a.readings.columns) == ["timestamp", "facility_id", *SENSORS]
    assert len(a.readings) == 90 * 24 * len(a.facilities)
    assert set(a.incidents["incident_type"]) <= set(INCIDENT_TYPES)
    # the baseline period is incident-free, including the warning signs
    cutoff = a.readings["timestamp"].min() + pd.Timedelta(days=30)
    assert (a.incidents["incident_time"] > cutoff).all()
    assert (a.incidents["precursor_start"].dropna() > cutoff).all()
    # incidents without a precursor exist: the test set includes the unforeseeable
    unforeseeable = a.incidents["incident_type"] == "sudden_grid_loss"
    assert a.incidents.loc[unforeseeable, "precursor_start"].isna().all()


def test_simulation_rejects_too_short_a_run():
    with pytest.raises(ValueError):
        simulate(days=40, baseline_days=30)


# --------------------------------------------------------------- detector


def test_normal_data_is_rarely_flagged():
    frame = normal_readings(24 * 120)
    detector = EarlyWarningDetector().fit(frame.iloc[: 24 * 30])
    later = detector.score(frame).iloc[24 * 30:]
    assert later["flagged"].mean() < 0.02
    assert episodes(later, persistence=3) == [] or len(episodes(later, persistence=3)) <= 2


def test_slow_drift_is_flagged_and_named():
    frame = normal_readings(24 * 40)
    drift_start = 24 * 35
    frame.loc[drift_start:, "pressure_bar"] += np.linspace(0, 0.03 * 6, len(frame) - drift_start)
    detector = EarlyWarningDetector().fit(frame.iloc[: 24 * 30])
    scored = detector.score(frame)
    found = episodes(scored.iloc[24 * 30:], persistence=3)
    assert found, "a six-sigma drift must raise an alert"
    first = found[0]
    assert first["signal"] == "pressure_bar" and first["kind"] == "level shift"
    assert first["direction"] == "above"
    assert first["raised_at"] >= frame["timestamp"].iloc[drift_start]
    # raised well before the drift ends
    assert first["raised_at"] < frame["timestamp"].iloc[-24]


def test_noisier_signal_is_flagged_as_instability():
    frame = normal_readings(24 * 40)
    start = 24 * 35
    rng = np.random.default_rng(1)
    frame.loc[start:, "pressure_bar"] += rng.normal(0, 0.03 * 3, len(frame) - start)
    scored = EarlyWarningDetector(DetectorConfig(use_isolation_forest=False)).fit(frame.iloc[: 24 * 30]).score(frame)
    found = episodes(scored.iloc[24 * 30:], persistence=3)
    assert found and found[0]["signal"] == "pressure_bar" and found[0]["kind"] == "instability"


def test_single_glitch_does_not_raise_an_alert():
    frame = normal_readings(24 * 40)
    frame.loc[24 * 36, "temp_c"] += 0.5 * 8          # one wild reading
    scored = EarlyWarningDetector(DetectorConfig(use_isolation_forest=False)).fit(frame.iloc[: 24 * 30]).score(frame)
    window = scored.iloc[24 * 36 - 2: 24 * 36 + 12]
    assert episodes(window, persistence=3) == []


def test_daily_cycle_is_removed():
    # the cycle (amplitude 2) dwarfs the noise (0.5); without removing it every peak would alarm
    frame = normal_readings(24 * 60)
    scored = EarlyWarningDetector().fit(frame.iloc[: 24 * 30]).score(frame)
    assert scored.iloc[24 * 30:]["flagged"].mean() < 0.02


def test_missing_values_and_constant_sensors_are_tolerated():
    frame = normal_readings(24 * 40)
    frame["valve_state"] = 1.0                        # never changes
    frame.loc[24 * 32: 24 * 32 + 5, "temp_c"] = np.nan
    scored = EarlyWarningDetector().fit(frame.iloc[: 24 * 30]).score(frame)
    assert np.isfinite(scored["score"]).all()
    assert not scored.iloc[24 * 32: 24 * 32 + 6]["flagged"].any()


def test_detector_input_errors():
    frame = normal_readings(24 * 40)
    with pytest.raises(ValueError, match="at least"):
        EarlyWarningDetector().fit(frame.iloc[:50])
    with pytest.raises(ValueError, match="timestamp"):
        EarlyWarningDetector().fit(frame.drop(columns="timestamp"))
    with pytest.raises(ValueError, match="non-numeric"):
        EarlyWarningDetector().fit(frame.assign(note="ok"))
    with pytest.raises(RuntimeError):
        EarlyWarningDetector().score(frame)
    fitted = EarlyWarningDetector().fit(frame.iloc[: 24 * 30])
    with pytest.raises(ValueError, match="lack sensor"):
        fitted.score(frame.drop(columns="temp_c"))
    with pytest.raises(ValueError):
        DetectorConfig(ewma_lambda=0)


# ----------------------------------------------------------------- alerts


def scored_frame(flags: list[int]) -> pd.DataFrame:
    stamps = pd.date_range("2026-03-01", periods=len(flags), freq="h")
    return pd.DataFrame({"timestamp": stamps, "score": [2.0 if f else 0.2 for f in flags],
                         "flagged": [bool(f) for f in flags], "signal": "s", "kind": "level shift",
                         "direction": "above", "sensors_over_limit": ["s" if f else "" for f in flags]})


def test_episode_rules():
    frame = scored_frame([0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    found = episodes(frame, persistence=3, cooldown=6)
    assert len(found) == 2
    # two flagged readings are not enough; the alert is raised on the third in a row
    assert found[0]["raised_at"] == frame["timestamp"].iloc[6]
    # a short quiet spell does not end the episode; six quiet readings do
    assert found[0]["ended_at"] == frame["timestamp"].iloc[10]
    assert found[1]["raised_at"] == frame["timestamp"].iloc[19]
    assert len(episodes(frame, persistence=1, cooldown=1)) == 4
    with pytest.raises(ValueError):
        episodes(frame, persistence=0)


def test_severity_levels():
    assert [severity(s) for s in (1.0, 1.49, 1.5, 2.9, 3.0, 9.0)] == [
        "advisory", "advisory", "warning", "warning", "critical", "critical"]


def test_alerts_carry_supply_chain_context():
    sim = simulate(days=100, seed=5)
    alerts = detect_alerts(sim.readings, sim.facilities)
    assert len(alerts) > 0
    row = alerts.iloc[0]
    assert row["message"].startswith("Supply-chain early warning")
    assert row["supply_chain_stage"] in {"fabrication", "assembly_test_packaging"}
    assert row["products_at_risk"] and row["share_of_supply_pct"] > 0
    assert set(alerts["likely_cause_category"]) <= {
        "power_or_utility_outage", "contamination_or_quality", "fire_or_industrial_accident"}
    assert (alerts["raised_at"] >= sim.readings["timestamp"].min() + pd.Timedelta(days=30)).all()
    assert (alerts["peak_score"] >= alerts["score_when_raised"]).all()

    # without a facilities table the alerts still work, with the context left blank
    bare = detect_alerts(sim.readings)
    assert len(bare) == len(alerts)
    assert (bare["supply_chain_stage"] == "unknown").all() and "not specified" in bare.iloc[0]["message"]


def test_detect_alerts_input_errors():
    sim = simulate(days=100, seed=5)
    with pytest.raises(ValueError, match="facility_id"):
        detect_alerts(sim.readings.drop(columns="facility_id"))
    with pytest.raises(ValueError, match="lacks column"):
        detect_alerts(sim.readings, sim.facilities.drop(columns="products"))
    with pytest.raises(ValueError, match="no readings after"):
        detect_alerts(sim.readings, baseline_days=1000)


# ------------------------------------------------------------- evaluation


def test_evaluation_classifies_alerts_and_measures_lead_time():
    incidents = pd.DataFrame([
        {"incident_id": "I1", "facility_id": "F", "incident_type": "drift", "incident_time": "2026-03-10 12:00"},
        {"incident_id": "I2", "facility_id": "F", "incident_type": "sudden", "incident_time": "2026-03-20 12:00"},
    ])
    alerts = pd.DataFrame([
        {"alert_id": "A1", "facility_id": "F", "raised_at": "2026-03-09 12:00"},   # 24 h early
        {"alert_id": "A2", "facility_id": "F", "raised_at": "2026-03-10 06:00"},   # also early, later
        {"alert_id": "A3", "facility_id": "F", "raised_at": "2026-03-20 13:00"},   # during the incident
        {"alert_id": "A4", "facility_id": "F", "raised_at": "2026-03-15 00:00"},   # nothing happened
        {"alert_id": "A5", "facility_id": "G", "raised_at": "2026-03-10 00:00"},   # other facility
    ])
    result = evaluate_alerts(alerts, incidents, monitored_facility_days=60)
    assert result["incidents"] == 2 and result["warned"] == 1 and result["recall"] == 0.5
    assert result["median_lead_time_hours"] == 24.0          # earliest alert counts
    assert result["alert_classes"] == {"A1": "early_warning", "A2": "early_warning", "A3": "late",
                                       "A4": "false_alarm", "A5": "false_alarm"}
    assert result["precision"] == 0.5
    assert result["false_alarms_per_30_facility_days"] == 1.0
    assert result["by_incident_type"]["sudden"] == {"incidents": 1, "warned": 0, "median_lead_time_hours": None}


def test_evaluation_with_no_alerts():
    incidents = pd.DataFrame([{"incident_id": "I1", "facility_id": "F", "incident_type": "drift",
                               "incident_time": "2026-03-10 12:00"}])
    empty = pd.DataFrame(columns=["alert_id", "facility_id", "raised_at"])
    result = evaluate_alerts(empty, incidents)
    assert result["warned"] == 0 and result["precision"] is None and result["median_lead_time_hours"] is None


def test_end_to_end_on_simulated_data_across_seeds():
    foreseeable = warned = sudden = sudden_warned = false_alarms = 0
    facility_days = 0.0
    for seed in (11, 12, 13):
        sim = simulate(days=150, seed=seed)
        result = evaluate_alerts(detect_alerts(sim.readings, sim.facilities), sim.incidents)
        for kind, row in result["by_incident_type"].items():
            if kind == "sudden_grid_loss":
                sudden, sudden_warned = sudden + row["incidents"], sudden_warned + row["warned"]
            else:
                foreseeable, warned = foreseeable + row["incidents"], warned + row["warned"]
        false_alarms += result["false_alarms"]
        facility_days += 120 * len(sim.facilities)
    assert foreseeable >= 20
    assert warned / foreseeable >= 0.8, "incidents with warning signs should mostly be caught"
    # incidents with no warning signs cannot be foreseen; allow a rare coincidence
    assert sudden_warned <= max(1, sudden // 4)
    assert false_alarms / facility_days * 30 < 1.0, "fewer than one false alarm per facility-month"


# ------------------------------------------------------------------ secom


def write_secom(tmp_path, runs: int = 400, sensors: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = rng.normal(100, 5, (runs, sensors))
    failed = rng.random(runs) < 0.1
    values[failed, :6] += 25                       # failing runs differ on a few sensors
    values[:, 7] = 3.0                             # a constant column
    values[rng.random((runs, sensors)) < 0.02] = np.nan
    values[:, 8] = np.nan                          # an empty column
    stamps = pd.date_range("2008-07-19 11:55", periods=runs, freq="h")
    data, labels = tmp_path / "secom.data", tmp_path / "secom_labels.data"
    with data.open("w") as handle:
        for row in values:
            handle.write(" ".join("NaN" if np.isnan(v) else f"{v:.4f}" for v in row) + "\n")
    with labels.open("w") as handle:
        for flag, stamp in zip(failed, stamps):
            handle.write(f'{1 if flag else -1} "{stamp:%d/%m/%Y %H:%M:%S}"\n')
    return data, labels, failed


def test_secom_adapter_on_a_synthetic_file(tmp_path, capsys):
    data, labels, failed = write_secom(tmp_path)
    values, loaded_failed, times = load_secom(data, labels)
    assert values.shape == (400, 30) and (loaded_failed == failed).all()
    assert times.is_monotonic_increasing and times.iloc[0] == pd.Timestamp("2008-07-19 11:55")

    result = screen_secom(values, loaded_failed)
    assert result["sensors_used"] == 28            # constant and empty columns dropped
    assert result["reference_runs"] == 200 and result["evaluated_runs"] == 200
    assert result["roc_auc"] > 0.9
    assert result["failure_rate_in_top_10pct_flagged"] > result["base_failure_rate"]

    assert main(["secom", "--data", str(data), "--labels", str(labels)]) == 0
    assert "ROC AUC" in capsys.readouterr().out


def test_secom_rejects_mismatched_files(tmp_path):
    data, labels, _ = write_secom(tmp_path)
    labels.write_text('-1 "19/07/2008 11:55:00"\n')
    with pytest.raises(ValueError, match="labels"):
        load_secom(data, labels)


# -------------------------------------------------------------------- cli


def test_cli_demo_and_file_round_trip(tmp_path, capsys):
    assert main(["demo", "--days", "100", "--seed", "5", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simulated"] is True and payload["incidents"] == 15

    assert main(["demo", "--days", "100", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED data" in out and "Supply-chain early warning" in out

    folder = tmp_path / "sim"
    assert main(["simulate", "--days", "100", "--seed", "5", "-o", str(folder)]) == 0
    alerts_file = tmp_path / "out" / "alerts.csv"
    assert main(["detect", "--readings", str(folder / "readings.csv"),
                 "--facilities", str(folder / "facilities.csv"), "-o", str(alerts_file)]) == 0
    capsys.readouterr()
    assert main(["evaluate", "--alerts", str(alerts_file), "--incidents", str(folder / "incidents.csv"),
                 "--json"]) == 0
    from_files = json.loads(capsys.readouterr().out)
    assert from_files["warned"] == payload["warned"] and from_files["alerts"] == payload["alerts"]


def test_cli_reports_missing_files(capsys, tmp_path):
    assert main(["detect", "--readings", str(tmp_path / "none.csv")]) == 2
    assert "not found" in capsys.readouterr().err
