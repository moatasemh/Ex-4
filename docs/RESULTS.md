# Results & Conclusion (Step 11)

## 1. Executive Summary

The car drives the race mat on its own, using only its roof camera.

- **Best run: 4 consecutive laps in 1:04** (64 s, about 16.0 s/lap).
- **3 recorded runs reached 3+ laps**, each with 3 laps in under 60 s.
- **Two short/aborted runs** in the same final series ended after 33.9 s and 30.1 s. The 30.1 s run was the first attempt right after a full battery recharge. The 4-lap run followed immediately after it.
- **Software:** 41/41 tests pass, `sim_score` = 27.68, and every benchmark limit is met.

The same vision and control code runs in the simulator and on the car. Only the settings under `control_real` and the `real` camera profile differ.

```bash
python -m src.run_real --no-swing
```

## 2. Live Track Demo

[![Phone view: 4 laps in 64 s](https://img.shields.io/badge/%E2%96%B6_Phone_View-4_Laps_%2F_64_s-e91e63?style=for-the-badge)](../assets/track_demo.mp4)
[![Car FPV overlay HUD](https://img.shields.io/badge/%E2%96%B6_Car_FPV-Overlay_HUD-2196f3?style=for-the-badge)](../assets/race_overlay_4laps.mp4)
[![Original FPV video](https://img.shields.io/badge/%E2%96%B6_Original-FPV_Video-4caf50?style=for-the-badge)](../assets/race_original_4laps.mp4)
[![Commands CSV](https://img.shields.io/badge/CSV-Wheel_%26_Speed-ff9800?style=for-the-badge)](../assets/race_commands_4laps.csv)

All four files show the 4-lap run of 25 December 2026, 01:45:

| File | Content |
| :--- | :--- |
| [`race_original_4laps.mp4`](../assets/race_original_4laps.mp4) | Original camera video |
| [`race_overlay_4laps.mp4`](../assets/race_overlay_4laps.mp4) | Same race with the lane center, `Wheel%` and `Speed%` |
| [`race_commands_4laps.csv`](../assets/race_commands_4laps.csv) | `time,frame,wheel,speed`, one row per video frame |
| [`track_demo.mp4`](../assets/track_demo.mp4) | Phone view of the track, recorded before class |

These are pre-class track recordings. The in-class demo (Step 10) will be recorded live.

## 3. Simulator vs. Physical Car

| | Simulator | Physical car |
| :--- | :--- | :--- |
| Laps | 4 in 60 s | 3 in < 60 s (3 recorded runs), best 4 in 64 s |
| Lap time | 14.07 s average | about 16.0 s (best run) |
| Latency | 170 ms (simulated) | 150 ms video, measured in Step 4 |
| Camera rate | 30 FPS | about 25 FPS |
| Vision + control time | < 4 ms/frame | < 4 ms/frame on recorded car video (limit 10 ms) |
| Lane found | not scored | 98.58 % train / 97.88 % validation video (limit 97 %) |
| Score | `sim_score` 27.68 | `real_score` 87.71 / 88.83 |

The 41 tests cover both sides: `tests/test_framework.py` and `tests/test_run_real.py`.

## 4. Real-Track Tuning Progression

Durations, FPS and speeds come from `commands.csv` in each folder of `recordings/races/`. Lap times come from the moments when the camera view returns to the starting view, so they are accurate to about 0.5 s.

| Recording | Length | FPS | Average speed command | What happened |
| :--- | ---: | ---: | ---: | :--- |
| `20261225_000133` | 345.0 s | 24.9 | 38.2 % | First long run. Laps of 128, 91, 72 and 53 s, with stalls and a steering oscillation of about 3 Hz |
| `20261225_004846` | 55.0 s | 25.0 | 52.0 % | Deadband modeled, oscillation gone. About 20 s/lap: 2 laps in 40 s, then off the mat |
| `20261225_005642` | 22.8 s | 25.0 | 50.5 % | Off the mat at the 2nd hairpin, stopped by the lost-lane fail-safe |
| `20261225_011147` | 60.9 s | 24.9 | 50.1 % | 2 laps in 40 s |
| `20261225_013219` | 33.9 s | 24.9 | 50.1 % | Short/aborted run |
| `20261225_013302` | 61.9 s | 25.0 | 50.6 % | **3 laps in 57 s** |
| `20261225_013628` | 64.9 s | 24.9 | 50.5 % | **3 laps in 57 s** |
| `20261225_014312` | 30.1 s | 25.0 | 50.3 % | Short/aborted run, first after a full recharge |
| `20261225_014530` | 65.0 s | 24.8 | 50.6 % | **4 laps in 64 s**, 3 laps in 48 s |

`recordings/` is not in git, so these folders exist only on the race computer. The files of the 4-lap run are in `assets/` (section 2).

## 5. Key Sim-to-Real Findings & Fixes

1. **Motor deadband under load (about 46 %).** The latency compensation assumed motion at speeds where the loaded car stood still, so the steering swung at about 3 Hz. With the deadband modeled in `control_real`, only slow steering changes of about 0.3 Hz remain.
2. **`lost_speed_pct: 50` (was 40).** 40 % is below the deadband, so a brief lane loss in a hairpin stalled the car.
3. **`last_turn` anti-flip filter** (`flip_frames: 3`, `flip_max_away_deg: 60`). Single noisy frames no longer send the lane search to the wrong side at full lock in the 2nd hairpin.
4. **Off-mat fail-safe** (`MIN_MAT_AHEAD = 0.95`). Off the mat, the detector no longer accepts a guessed lane, so the car stops after 1 s without a lane.
5. **`--no-swing` and battery warm-up.** Following the lane center improved the entry into the 2nd hairpin. Right after a full charge, do a short warm-up run first: the 30.1 s run came at peak battery voltage.

## 6. Conclusion & Next Steps

The simple modular design worked because each problem could be isolated: recordings showed the fault, one module or setting was changed, and the tests and benchmark confirmed that nothing else broke. The simulator was good enough to develop the controller, but the deadband under load only showed up on the track.

**Known limits:** the car runs wide over the outer line at the 2nd hairpin, so the laps above are completed laps, not laps without a lane departure. The simulator also still shows 4 departures per minute. Speed also depends on the battery voltage.

**To go faster:** compensate the throttle for battery voltage, reduce camera latency, and tighten the 2nd hairpin before raising the speed.
