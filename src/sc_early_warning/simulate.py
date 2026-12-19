"""Generate SIMULATED facility readings with labelled incidents.

Real fab sensor data is confidential, so the tool ships with a simulator to
exercise the pipeline end to end. Everything this module produces is
synthetic: results on it show that the method works as designed, not how it
would perform in a real plant.

The simulation is built to be a fair test rather than an easy one:

* readings have a daily cycle and random noise;
* isolated sensor glitches occur at random and must not raise alerts;
* some incidents (``sudden_grid_loss``) have no warning signs at all, so no
  detector can catch them early.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

#: sensor -> (signal group, baseline level, noise standard deviation, daily-cycle amplitude)
SENSORS: dict[str, tuple[str, float, float, float]] = {
    "grid_voltage_pu": ("power", 1.000, 0.004, 0.003),
    "grid_frequency_hz": ("power", 60.00, 0.012, 0.000),
    "n2_pressure_bar": ("gas", 7.00, 0.030, 0.020),
    "n2_oxygen_ppb": ("gas", 5.00, 0.400, 0.100),
    "exhaust_temp_c": ("thermal", 42.0, 0.500, 1.500),
    "cleanroom_particles_m3": ("environment", 120.0, 12.00, 15.00),
    "incoming_lot_metal_ppb": ("material", 0.500, 0.040, 0.000),
}

#: signal group -> the cause category it most plausibly precedes
#: (vocabulary of the semiconductor-disruption-events dataset)
GROUP_TO_CAUSE: dict[str, str] = {
    "power": "power_or_utility_outage",
    "gas": "contamination_or_quality",
    "material": "contamination_or_quality",
    "environment": "contamination_or_quality",
    "thermal": "fire_or_industrial_accident",
}


@dataclass(frozen=True)
class IncidentType:
    cause_category: str
    precursor_hours: int
    #: sensor -> (shift of the mean in noise SDs at the end of the precursor, noise multiplier)
    effects: dict[str, tuple[float, float]]
    ramp: bool = True   # True: the shift grows linearly; False: it is a step


INCIDENT_TYPES: dict[str, IncidentType] = {
    "power_dip": IncidentType("power_or_utility_outage", 18, {
        "grid_voltage_pu": (-4.0, 2.5), "grid_frequency_hz": (0.0, 2.0)}),
    "gas_contamination": IncidentType("contamination_or_quality", 48, {
        "n2_oxygen_ppb": (6.0, 1.0), "n2_pressure_bar": (-2.0, 1.0)}),
    "thermal_event": IncidentType("fire_or_industrial_accident", 24, {
        "exhaust_temp_c": (5.0, 1.0), "cleanroom_particles_m3": (3.0, 1.0)}),
    "material_excursion": IncidentType("contamination_or_quality", 36, {
        "incoming_lot_metal_ppb": (4.0, 1.0)}, ramp=False),
    # Arrives with no precursor: an honest test must include what cannot be foreseen.
    "sudden_grid_loss": IncidentType("power_or_utility_outage", 0, {}),
}

#: Illustrative facilities. The supply shares are made-up example inputs.
FACILITIES = pd.DataFrame([
    {"facility_id": "FAB-A", "facility_name": "Example wafer fab A", "supply_chain_stage": "fabrication",
     "products": "automotive MCU; power devices", "share_of_supply_pct": 35.0,
     "downstream_sectors": "automotive; industrial"},
    {"facility_id": "FAB-B", "facility_name": "Example wafer fab B", "supply_chain_stage": "fabrication",
     "products": "analog ICs", "share_of_supply_pct": 20.0, "downstream_sectors": "industrial; medical"},
    {"facility_id": "OSAT-C", "facility_name": "Example assembly and test site C",
     "supply_chain_stage": "assembly_test_packaging", "products": "automotive MCU packaging",
     "share_of_supply_pct": 50.0, "downstream_sectors": "automotive"},
])

INCIDENT_HOURS = 6        # how long the incident itself disturbs the readings
GLITCH_RATE = 0.0015      # share of readings hit by an isolated sensor glitch


@dataclass(frozen=True)
class Simulation:
    readings: pd.DataFrame
    incidents: pd.DataFrame
    facilities: pd.DataFrame

    def save(self, folder: str | Path) -> Path:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.readings.to_csv(out / "readings.csv", index=False)
        self.incidents.to_csv(out / "incidents.csv", index=False)
        self.facilities.to_csv(out / "facilities.csv", index=False)
        return out


def simulate(*, days: int = 180, baseline_days: int = 30, incidents_per_facility: int = 5,
             seed: int = 7, start: str = "2026-01-01") -> Simulation:
    """Hourly readings for the example facilities, with labelled incidents.

    The first ``baseline_days`` are incident-free so a detector can learn
    normal behaviour from them.
    """
    if days <= baseline_days + 20:
        raise ValueError("days must exceed baseline_days by more than 20")
    rng = np.random.default_rng(seed)
    hours = days * 24
    timestamps = pd.date_range(start, periods=hours, freq="h")
    hour_of_day = timestamps.hour.to_numpy()
    names = list(SENSORS)
    type_names = list(INCIDENT_TYPES)

    frames, incident_rows = [], []
    for facility_id in FACILITIES["facility_id"]:
        phase = rng.uniform(0, 2 * np.pi)
        data = np.empty((hours, len(names)))
        noise_sd = np.array([SENSORS[n][2] for n in names])
        for j, name in enumerate(names):
            _, level, sd, cycle = SENSORS[name]
            data[:, j] = level + cycle * np.sin(2 * np.pi * hour_of_day / 24 + phase) + rng.normal(0, sd, hours)

        # Incidents: spread over the monitored period, never overlapping.
        first, last = baseline_days * 24 + 72, hours - 48
        slots = np.linspace(first, last, incidents_per_facility + 1)
        for k in range(incidents_per_facility):
            at = int(rng.uniform(slots[k] + 60, slots[k + 1] - 12))
            kind = type_names[(k + int(rng.integers(0, len(type_names)))) % len(type_names)]
            spec = INCIDENT_TYPES[kind]
            begin = at - spec.precursor_hours
            for sensor, (shift, spread) in spec.effects.items():
                j = names.index(sensor)
                length = spec.precursor_hours
                profile = np.linspace(1 / length, 1.0, length) if spec.ramp else np.ones(length)
                data[begin:at, j] += shift * noise_sd[j] * profile
                if spread != 1.0:
                    extra = np.sqrt(spread**2 - 1) * noise_sd[j] * profile
                    data[begin:at, j] += rng.normal(0, 1, length) * extra
            # The incident itself: a large disturbance on the sensors of its cause.
            hit = [n for n in names if GROUP_TO_CAUSE[SENSORS[n][0]] == spec.cause_category]
            for sensor in hit:
                j = names.index(sensor)
                data[at:at + INCIDENT_HOURS, j] += rng.choice([-1, 1]) * 12 * noise_sd[j]
            incident_rows.append({
                "incident_id": f"{facility_id}-I{k + 1}", "facility_id": facility_id,
                "incident_type": kind, "cause_category": spec.cause_category,
                "precursor_start": timestamps[begin] if spec.precursor_hours else pd.NaT,
                "incident_time": timestamps[at],
            })

        # Isolated one-reading glitches, including during the baseline.
        glitches = rng.random((hours, len(names))) < GLITCH_RATE
        data[glitches] += (rng.choice([-1, 1], size=glitches.sum()) * rng.uniform(5, 8, size=glitches.sum())
                           * np.broadcast_to(noise_sd, data.shape)[glitches])

        frame = pd.DataFrame(data, columns=names)
        frame.insert(0, "facility_id", facility_id)
        frame.insert(0, "timestamp", timestamps)
        frames.append(frame)

    readings = pd.concat(frames, ignore_index=True)
    incidents = pd.DataFrame(incident_rows).sort_values(["incident_time", "facility_id"], ignore_index=True)
    return Simulation(readings, incidents, FACILITIES.copy())
