# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kiowayyy2109/makefun-vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kiowayyy2109/makefun-vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A standard-library-only Python classifier for machine-vibration time series. For each case it decides between `sustained_rise`, `step_stable`, `spike_recovery`, `no_change` and `insufficient_data`, and estimates the onset time of a change when there is one.

**How it works**

1. **Floor split** — readings logged while the sensor is inactive form a tight low cluster; candidate splits at every sizeable log-gap are tried in order (one huge glitch can open a wider gap than the floor boundary itself) and the first that qualifies separates floor from active readings.
2. **Glitch marking** — a reading far from both neighbouring local medians, where the two sides agree with each other, is an isolated glitch: excluded from level estimation but still counted for the insufficient-data rules.
3. **Insufficient-data rules** — too few supported active readings, too short an active span, or a clear departure confined to the last 2–5 readings (rule C, with a guard against merely returning to an earlier high regime).
4. **Shape decision** — robust time-binned log levels (daily medians first, so dense bursts cannot outweigh other days; bins at least 7 days wide so a weekly cycle averages out) feed a flat/flat segmentation for pre/post levels, a fine-bin peak for spikes, and flat-then-linear kink fits in both log and value space for rises. Fitted kinks are verified against the actual daily levels, so a phantom kink in the flat pre-period is moved to the first real departure.
5. **Onset refinement** — steps and spikes are dated by bracket midpoints around the first confirmed crossing (on a median-smoothed series, so a lone glitch cannot fake the crossing) or around the spike's excursion run.

Validated at **8/8 on the kit's public examples** and **59/60 on a 60-case synthetic suite** mimicking the generator (label agreement 59/60), after a measured tuning pass over four independent suite seeds.

Bounty: https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads one JSON case per `*.in` file (`{"timestamps": [...], "values": [...]}`), writes one `{"label": ..., "onset_time": ...}` JSON line per `*.out` file. Python 3 standard library only, deterministic.
