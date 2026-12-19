"""Command-line interface: ``sc-early-warning <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .alerts import detect_alerts
from .detect import DetectorConfig
from .evaluate import evaluate_alerts
from .simulate import simulate


def _config(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(target_false_alarm_rate=args.false_alarm_rate,
                          use_isolation_forest=not args.no_isolation_forest)


def _read(path: str, what: str) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"{what} file not found: {file}")
    return pd.read_csv(file)


def _facility_days(readings: pd.DataFrame, baseline_days: float) -> float:
    stamps = pd.to_datetime(readings["timestamp"])
    span = stamps.groupby(readings["facility_id"]).agg(lambda s: (s.max() - s.min()).total_seconds() / 86400)
    return float((span - baseline_days).clip(lower=0).sum())


def _print_alerts(alerts: pd.DataFrame, limit: int | None = None) -> None:
    shown = alerts if limit is None else alerts.head(limit)
    for alert in shown.itertuples(index=False):
        print(f"  {alert.raised_at}  {alert.message}")
    if limit is not None and len(alerts) > limit:
        print(f"  ... and {len(alerts) - limit} more")


def _print_evaluation(result: dict, simulated: bool) -> None:
    def hours(value) -> str:
        return "n/a" if value is None else f"{value:.0f} h"

    print("Evaluation against labelled incidents" + (" (SIMULATED data)" if simulated else ""))
    print(f"  Incidents warned of in advance   {result['warned']} of {result['incidents']}"
          + ("" if result["recall"] is None else f" ({result['recall']:.0%})"))
    print(f"  Median warning lead time         {hours(result['median_lead_time_hours'])}")
    print(f"  Alerts raised                    {result['alerts']} "
          f"({result['early_warning_alerts']} early warnings, {result['late_alerts']} late, "
          f"{result['false_alarms']} false alarms)")
    if result["false_alarms_per_30_facility_days"] is not None:
        print(f"  False alarms per facility-month  {result['false_alarms_per_30_facility_days']:g}")
    print("  By incident type")
    for kind, row in result["by_incident_type"].items():
        print(f"    {kind:<20} warned {row['warned']} of {row['incidents']}, "
              f"median lead {hours(row['median_lead_time_hours'])}")


def _json_safe(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("incident_detail", "alert_classes")}


# ---------------------------------------------------------------- commands


def cmd_simulate(args: argparse.Namespace) -> int:
    sim = simulate(days=args.days, baseline_days=args.baseline_days, seed=args.seed)
    out = sim.save(args.output)
    print(f"wrote SIMULATED readings ({len(sim.readings)} rows), {len(sim.incidents)} labelled incidents "
          f"and {len(sim.facilities)} facilities to {out}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    readings = _read(args.readings, "readings")
    facilities = _read(args.facilities, "facilities") if args.facilities else None
    alerts = detect_alerts(readings, facilities, baseline_days=args.baseline_days, config=_config(args),
                           persistence=args.persistence)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        alerts.to_csv(args.output, index=False)
        print(f"wrote {len(alerts)} alerts to {args.output}")
    else:
        print(f"{len(alerts)} supply-chain early-warning alert(s)")
        _print_alerts(alerts)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    alerts = _read(args.alerts, "alerts")
    incidents = _read(args.incidents, "incidents")
    result = evaluate_alerts(alerts, incidents, horizon_hours=args.horizon_hours)
    if args.json:
        print(json.dumps(_json_safe(result), indent=2))
    else:
        _print_evaluation(result, simulated=False)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    sim = simulate(days=args.days, baseline_days=args.baseline_days, seed=args.seed)
    alerts = detect_alerts(sim.readings, sim.facilities, baseline_days=args.baseline_days,
                           config=_config(args), persistence=args.persistence)
    result = evaluate_alerts(alerts, sim.incidents,
                             monitored_facility_days=_facility_days(sim.readings, args.baseline_days),
                             horizon_hours=args.horizon_hours)
    if args.json:
        print(json.dumps({"simulated": True, "seed": args.seed, **_json_safe(result)}, indent=2))
        return 0
    print(f"SIMULATED data: {len(sim.facilities)} example facilities, {args.days} days of hourly readings, "
          f"seed {args.seed}.")
    print("These results show the method working as designed, not real-plant performance.\n")
    print(f"{len(alerts)} supply-chain early-warning alert(s); first {min(len(alerts), args.show)} shown")
    _print_alerts(alerts, args.show)
    print()
    _print_evaluation(result, simulated=True)
    return 0


def cmd_secom(args: argparse.Namespace) -> int:
    from .secom import load_secom, screen_secom

    values, failed, _ = load_secom(args.data, args.labels)
    result = screen_secom(values, failed, reference_fraction=args.reference_fraction)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print("SECOM process-quality screening (real, public semiconductor process data)")
    print(f"  Runs: {result['runs']}; sensors used: {result['sensors_used']} of {result['sensors_total']}")
    print(f"  Fitted on the first {result['reference_runs']} runs without labels; "
          f"evaluated on the next {result['evaluated_runs']}")
    print(f"  Failing runs in the evaluated part: {result['failures_in_evaluated_runs']} "
          f"({result['base_failure_rate']:.1%})")
    print(f"  ROC AUC of the anomaly score against pass/fail: {result['roc_auc']:.3f} (0.5 = chance)")
    print(f"  Failure rate among the 10% most anomalous runs: "
          f"{result['failure_rate_in_top_10pct_flagged']:.1%}")
    return 0


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sc-early-warning",
        description="Supply-chain early warning from facility readings: detect abnormal power, gas, "
                    "thermal and material-quality signals and report the supply they put at risk.",
    )
    parser.add_argument("--version", action="version", version=f"sc-early-warning {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    sim = argparse.ArgumentParser(add_help=False)
    sim.add_argument("--days", type=int, default=180, help="length of the simulation (default 180)")
    sim.add_argument("--seed", type=int, default=7, help="random seed (default 7)")

    det = argparse.ArgumentParser(add_help=False)
    det.add_argument("--baseline-days", type=float, default=30,
                     help="incident-free days at the start used to learn normal behaviour (default 30)")
    det.add_argument("--persistence", type=int, default=3,
                     help="consecutive abnormal readings needed to raise an alert (default 3)")
    det.add_argument("--false-alarm-rate", type=float, default=0.001,
                     help="target share of normal readings past the limit (default 0.001)")
    det.add_argument("--no-isolation-forest", action="store_true",
                     help="use only the per-sensor control charts")

    ev = argparse.ArgumentParser(add_help=False)
    ev.add_argument("--horizon-hours", type=float, default=72,
                    help="an alert counts as a warning if raised this long before an incident (default 72)")
    ev.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("demo", parents=[sim, det, ev], help="simulate, detect and evaluate in one step")
    p.add_argument("--show", type=int, default=8, help="number of alerts to print (default 8)")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("simulate", parents=[sim], help="write simulated readings, incidents and facilities")
    p.add_argument("--baseline-days", type=int, default=30)
    p.add_argument("-o", "--output", default="simulated", metavar="DIR")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("detect", parents=[det], help="raise alerts from a readings file")
    p.add_argument("--readings", required=True, metavar="CSV",
                   help="columns: timestamp, facility_id, then one numeric column per sensor")
    p.add_argument("--facilities", metavar="CSV",
                   help="supply-chain context: facility_id, supply_chain_stage, products, "
                        "share_of_supply_pct, downstream_sectors")
    p.add_argument("-o", "--output", metavar="CSV", help="write alerts to a file instead of printing")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("evaluate", parents=[ev], help="score an alerts file against labelled incidents")
    p.add_argument("--alerts", required=True, metavar="CSV")
    p.add_argument("--incidents", required=True, metavar="CSV",
                   help="columns: incident_id, facility_id, incident_type, incident_time")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("secom", help="screen the public UCI SECOM dataset (download it first)")
    p.add_argument("--data", required=True, metavar="FILE", help="path to secom.data")
    p.add_argument("--labels", required=True, metavar="FILE", help="path to secom_labels.data")
    p.add_argument("--reference-fraction", type=float, default=0.5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_secom)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
