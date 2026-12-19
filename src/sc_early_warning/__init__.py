"""supply-chain-facility-early-warning: detect abnormal facility readings
(power, process gas, thermal, cleanliness, incoming-material quality) and
report the supply they put at risk, before production is lost.

    >>> from sc_early_warning import simulate, detect_alerts, evaluate_alerts
    >>> sim = simulate(seed=7)                       # SIMULATED readings
    >>> alerts = detect_alerts(sim.readings, sim.facilities)
    >>> evaluate_alerts(alerts, sim.incidents)["recall"]
"""

__version__ = "0.1.0"

from .alerts import detect_alerts, episodes, severity  # noqa: E402
from .detect import DetectorConfig, EarlyWarningDetector  # noqa: E402
from .evaluate import evaluate_alerts  # noqa: E402
from .simulate import GROUP_TO_CAUSE, INCIDENT_TYPES, SENSORS, Simulation, simulate  # noqa: E402

__all__ = [
    "DetectorConfig", "EarlyWarningDetector", "GROUP_TO_CAUSE", "INCIDENT_TYPES", "SENSORS",
    "Simulation", "__version__", "detect_alerts", "episodes", "evaluate_alerts", "severity", "simulate",
]
