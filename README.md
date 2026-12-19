# supply-chain-facility-early-warning

Supply-chain early warning from facility readings. The tool watches power,
process-gas, thermal, cleanliness and incoming-material-quality signals at a
production site, detects abnormal behaviour before it becomes an incident,
and reports what that puts at risk in the supply chain: the stage, the
products, the share of supply and the downstream sectors.

Fires, power failures and contamination inside plants account for 9 of the 32
events in the
[semiconductor-disruption-events](https://github.com/nadiaislamtanha225-sketch/semiconductor-disruption-events)
dataset. Unlike an earthquake, many of them are preceded by measurable signs.

```
Supply-chain early warning (critical): FAB-A [fabrication] shows level shift in
exhaust_temp_c above normal, peaking at 3.1x the alert limit. Likely risk: fire
or industrial accident. Supply at risk: automotive MCU; power devices, 35% of supply.
```

## Status: a tested method, demonstrated on simulated data

Real fab sensor data is confidential, so version 0.1.0 is demonstrated on a
built-in **simulator**. Results on simulated data show that the method works
as designed. They are **not** evidence of performance in a real plant, where
signals are messier and incidents rarer. Validating the tool on real readings
needs a manufacturing partner.

The simulation is designed as a fair test: readings have a daily cycle and
noise, isolated sensor glitches occur at random, and one incident type
(`sudden_grid_loss`) has no warning signs at all, so it cannot be caught early.

Result of `sc-early-warning demo` (three example facilities, 180 days of
hourly readings, seed 7):

| Measure (simulated data) | Result |
|---|---|
| Incidents warned of in advance | 12 of 15 |
| Incidents with warning signs that were caught | 12 of 12 |
| Incidents without warning signs that were caught | 0 of 3 |
| Median warning lead time | 22 hours |
| False alarms | 5 (0.33 per facility per month) |

Across five other seeds the tool warned of 10 to 13 of 15 incidents, with 0
to 6 false alarms per run.

## Install and use

Requires Python 3.10 or later, with numpy, pandas and scikit-learn.

```
python -m pip install -e ".[dev]"

sc-early-warning demo                       # simulate, detect and evaluate in one step
sc-early-warning simulate -o simulated      # write example readings, incidents, facilities
sc-early-warning detect --readings simulated/readings.csv --facilities simulated/facilities.csv -o alerts.csv
sc-early-warning evaluate --alerts alerts.csv --incidents simulated/incidents.csv
```

### Your own data

`detect` needs a readings file with a `timestamp` column, a `facility_id`
column and one numeric column per sensor. The first `--baseline-days`
(default 30) of each facility must be incident-free; the tool learns normal
behaviour from them.

The optional facilities file gives each alert its supply-chain context:

| Column | Meaning |
|---|---|
| `facility_id` | Matches the readings file |
| `supply_chain_stage` | For example `fabrication` or `assembly_test_packaging` |
| `products` | What the site makes, separated by `;` |
| `share_of_supply_pct` | Share of your supply of those products that depends on the site |
| `downstream_sectors` | Sectors fed by those products |

## How it works

1. **Learn normal.** For each facility and sensor, the daily cycle and the
   typical spread are estimated from the baseline using medians, so a few
   glitches in the baseline do no harm.
2. **Watch three things** on every new reading:
   - *level*: an exponentially weighted moving average of the standardised
     reading, which reveals slow drifts and sustained shifts;
   - *instability*: the same average of the squared reading, which reveals a
     signal becoming noisier;
   - *multivariate pattern*: an Isolation Forest over all sensors, for
     unusual combinations.
3. **Calibrate limits** on the baseline to a target false-alarm rate, per
   facility and sensor.
4. **Raise an alert** only after three consecutive abnormal readings, so a
   single glitch is ignored. The alert names the sensor, the kind of change
   and how far past its limit it went.
5. **Translate to supply-chain risk.** The signal's group maps to a likely
   cause category (power, contamination or quality, fire or accident), and
   the facility's context gives the supply at risk.

The cause category uses the same vocabulary as the disruption-events
dataset, so an alert can be passed to the
[supply-chain-recovery-time-estimator](https://github.com/nadiaislamtanha225-sketch/supply-chain-recovery-time-estimator)
to ask how long such an incident has historically taken to recover from.

## Evaluation rules

- An incident counts as warned when an alert was raised at that facility in
  the 72 hours before it. Lead time runs from the moment the alert was raised.
- An alert raised during an incident is counted as late: correct, but no
  warning. It earns no credit and is not a false alarm.
- Every other alert is a false alarm.

## Real process data: UCI SECOM

`sc-early-warning secom` screens the public
[UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) (1,567
real semiconductor production runs, 590 sensors, pass/fail labels) for runs
with unusual sensor patterns and reports how well those match quality
failures. The dataset is not bundled; download `secom.data` and
`secom_labels.data` and pass their paths. This adapter is tested on a
synthetic file in the SECOM format; no result on the real dataset is
reported here yet.

## Limitations

- **Simulated evidence only**, as described above.
- **The simulator and the detector were written together.** The detector is
  a general method, not tuned to the simulator's incident shapes, but an
  independent test set would be stronger evidence.
- **Needs a clean baseline.** If the first 30 days contain an incident, the
  tool learns it as normal.
- **Warning is not prevention.** An alert buys time only if someone acts on it.
- **Sensor groups are illustrative.** The mapping from a signal to a likely
  cause must be set for a real plant's sensors.

## Licence

MIT ([LICENSE](LICENSE)).
