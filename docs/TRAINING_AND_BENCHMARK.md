# Training Mechanism & Benchmark (Step 7)

"Training" here means tuning the numbers in `config/params.yaml` with a small automatic search. There is no neural network. One benchmark measures how good a config is, and the trainer changes one number at a time and keeps what scores better.

| File | Job |
| :--- | :--- |
| `src/eval/benchmark.py` | Measures a config in the simulator and on the real videos |
| `src/eval/train.py` | Searches for better values |
| `config/params.yaml`, section `eval` | Videos, score weights, limits, search ranges |

## 1. Commands

```bash
python -m src.eval.benchmark --mode all --out reports/benchmark.json     # or --mode sim / real
python -m src.eval.train --target sim_control --trials 8
python -m src.eval.train --target real_vision --trials 8 --save-best reports/best_params.yaml
```

- The benchmark exits with an error if a limit in `eval.limits` is broken, so it also works as a regression check.
- `--save-best` writes a full tuned copy of `params.yaml`. `config/params.yaml` itself changes **only** with `--apply`, and its comments are kept.
- `recordings/` is not in git. `--mode real` and `--target real_vision` need the two videos there.

## 2. Data split

| Split | Source | Used for |
| :--- | :--- | :--- |
| Train | `raw_20261224_002836 - Trim.mp4` (1199 frames) | The only video the `real_vision` search sees |
| Validation | `raw_20261224_002939.mp4` (756 frames) | Checked once after the search. Worse score = result thrown away |
| Simulator | 60 s nominal run + two 20 s runs starting at ±2 cm and ±10° | `sim_control` search |

**Limits of this split.** The `real` profile was fitted to both recordings in Step 6, so the validation video is only a fair test for changes made from now on. Both videos also come from the same session. Record a new video on race day and use it as a fresh validation video.

## 3. Scores

Higher is better, and a score can be negative. Compute time is not part of a score, so the same config always gets the same score on the same software versions.

```text
run score  = 100 * (60 / avg_lap_s) / 4  - 15 * off_track_pct  - 10 * off_track_events_per_minute  - 1 * steering_jitter
sim_score  = 0.7 * nominal run score  +  0.3 * average of the perturbed run scores
real_score = detection_rate_pct  - 2 * centerline_jump_rate_pct  - 1 * steering_jitter
```

| Metric | Meaning |
| :--- | :--- |
| `laps_60s`, `avg_lap_s` | Finished laps in the nominal run, clean or not. No finished lap = pace 0 |
| `clean_laps` | Laps in which no corner of the car left the lane |
| `off_track_events`, `off_track_pct` | Departures from the lane, and share of the time spent outside |
| `steering_jitter` | Average wheel% change between two frames. Includes real steering, so it is never 0 |
| `detection_rate_pct` | Frames in which a lane was reported |
| `centerline_jump_rate_pct` | Frame pairs where the lane moved > 3 cm or turned > 30°. The car turns at most about 12° per frame, so these are detection errors |

**Why departures cost so much.** With the first weights (10 per %, 5 per event) the search preferred a faster car that left the lane more often (12.85 s laps, but 5 departures instead of 4). The race counts clean laps, so both costs were raised.

**What `real_score` cannot see.** The videos have no hand-marked lane, so it measures whether the detector is steady, not whether it is right. Always watch the overlay video before accepting a vision change.

## 4. Training loop

1. Score the current config.
2. Move the first parameter one step up. If the score does not improve, try one step down. Keep an improvement, otherwise put the old value back.
3. Go on with the next parameter. After a full round without improvement, halve the steps.
4. Stop after `--trials` candidates and print before / after.
5. `real_vision` only: compare before / after on the validation video and reject a worse result.

There is no randomness. Ranges are in `eval.train`, most promising first, so a short search only reaches the first few parameters. Two groups are left out on purpose:
- Measured car, camera and latency values. They describe reality and are not ours to tune.
- The thresholds that decide whether a lane counts as found (`min_confidence`, `good_score`, ...). Lowering them would raise the detection rate without better vision.

## 5. Results (24 December 2026, current `config/params.yaml`)

### Simulator, latency 170 ms: `sim_score` = 27.68

| | Nominal | +2 cm, +10° | -2 cm, -10° |
| :--- | ---: | ---: | ---: |
| Run length | 60 s | 20 s | 20 s |
| Laps finished | 4 | 1 | 1 |
| **Clean laps** | **0** | **0** | **0** |
| Average lap | 14.07 s | 14.20 s | 14.53 s |
| Off-track events | 4 | 1 | 2 |
| Off-track time | 1.83 % | 1.17 % | 5.00 % |
| Steering jitter | 3.75 | 3.37 | 3.27 |
| Run score | 35.32 | 54.77 | -35.06 |

**Open problem:** the pace target is met, but the car leaves the lane about once per lap, so no lap is clean. SRS Gate 3 (4 clean laps/min, 0 departures) is **not** passed yet.

### Real videos, profile `real`

| | Train | Validation |
| :--- | ---: | ---: |
| Lane found | 99.08 % | 98.41 % |
| Centerline jumps | 3.81 % | 2.85 % |
| Steering jitter | 3.55 | 3.32 |
| `real_score` | 87.90 | 89.40 |

Vision + control took 2.7-3.9 ms per frame in the simulator and 3.1-4.6 ms on the videos (average, two runs), p95 below 6 ms. The limit is 10 ms.

### Training, 8 trials each (nothing was applied)

| Target | Before | After | Decision |
| :--- | ---: | ---: | :--- |
| `sim_control` | 27.68 | 37.49 | **Do not apply yet**, see below |
| `real_vision`, train video | 87.90 | 90.78 | |
| `real_vision`, validation video | 89.40 | 87.31 | **Rejected** automatically: overfitting |

The `sim_control` result (`outside_cm` 4.8, `min_turn_pct` 36.5, `max_pct` 51, `kp` 2.8) gives 12.89 s laps and 1.61 % off-track time, still with 0 clean laps. A separate 30 s check on conditions the search had not seen gave a mixed picture:

| Condition | Current: events / off-track / score | Tuned: events / off-track / score |
| :--- | ---: | ---: |
| Start +1 cm, 5° | 2 / 1.00 % / 47.9 | 2 / 2.11 % / 39.3 |
| Start -1 cm, 5° | 2 / 1.78 % / 35.9 | 3 / 2.22 % / 17.2 |
| Lighting noise on | 3 / 2.33 % / 7.7 | 2 / 1.78 % / 45.1 |
| Latency 130 ms | 2 / 1.33 % / 43.2 | 2 / 1.56 % / 46.3 |
| Latency 200 ms | 2 / 2.00 % / 34.1 | 2 / 1.78 % / 44.9 |
| Latency 230 ms | 2 / 2.00 % / 33.3 | 2 / 6.67 % / -32.0 |

The faster setup has less margin when the real latency is higher than measured. The next tuning goal should be zero departures, even at a slower pace.

### Post-Track Update (25 Dec 2026)

Two changes from the track sessions affect only the `real` profile: the off-mat fail-safe (`MIN_MAT_AHEAD`) and the `last_turn` anti-flip filter. The tables above keep the 24 December baseline.

| | Train | Validation |
| :--- | ---: | ---: |
| Lane found, before | 99.08 % | 98.41 % |
| Lane found, now | 98.58 % | 97.88 % |
| `real_score`, before | 87.90 | 89.40 |
| `real_score`, now | 87.71 | 88.83 |

- Both videos stay above the 97 % limit. The small drop is expected: the detector now reports "no lane" in frames where it used to guess.
- `sim_score` is still 27.68, because the simulator uses neither change.
- `real_score` can differ slightly between computers, because video decoding differs.
