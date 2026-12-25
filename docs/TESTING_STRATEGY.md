# Testing Strategy (Step 8)

Cheap tests run often, expensive tests run rarely. Nothing reaches the track before every level below it passes.

| Level | What | When | Time |
| :--- | :--- | :--- | :--- |
| 1. Unit | `pytest -v` | After every change | about 5 s |
| 2. Integration & regression | `python -m src.eval.benchmark --mode all` | Before every commit that touches vision, control or config | about 30 s |
| 3. Hardware & safety | Fake driver tests + checklist with the car on a stand | Before every track session | about 5 min |
| 4. Track | Three stages, slow to fast | On the track | about 15 min |

Setup: `pip install -r requirements.txt pytest`

## 1. Unit tests (`tests/test_framework.py`)

All **41 tests** pass, including those for the real-car program in `tests/test_run_real.py`.

No car, network or recordings needed. A fake socket replaces the real one, so a test can never move a car.

| Part | Guaranteed |
| :--- | :--- |
| UDP packet | 16 bytes, correct XOR checksum, 0 / 50 / 100 % map to the calibrated bytes |
| No reverse | For any input to `send_command`, throttle stays within `0x80`..`throttle_max_byte`; a negative speed is a stop |
| Driver | Steering stays within its locks, survives a network error, sends 10 stop packets after a crash or Ctrl+C |
| `LaneDetector` | Finds the lane in `assets/sample_fpv.png`, measures known positions in the simulator to 1 cm with the right sign, reports "no lane" on black, white and bare pink images |
| `Controller` | Wheel and speed always in 0-100, same input = same output, steers towards the lane, stops when the lane stays lost |
| `CarEnvironment` | The simulator follows the interface: 640x360 BGR frames, no reverse, `stop()` stops |
| Benchmark & trainer | Worse driving scores lower, search ranges contain no measured values, YAML edits keep comments |

**Exception:** `send_raw()` is only for calibration. It limits bytes to 0-255 and does **not** prevent reverse. Autonomous code must use `send_command()`.

## 2. Integration & regression tests

A 4-second closed-loop drive and a speed check are part of `pytest`. The full benchmark fails if one of these limits (`eval.limits`) is broken:

| Check | Limit | Current |
| :--- | ---: | ---: |
| Simulator laps in 60 s | >= 4 | 4 |
| Simulator off-track time | <= 2.5 % | 1.83 % |
| Lane found, train / validation video | >= 97 % | 98.58 % / 97.88 % |
| Vision + control, average | < 10 ms/frame | below 4 ms |

These limits detect a step backwards. They do **not** mean "ready to race": SRS Gate 3 also requires 0 lane departures, and the simulator currently shows 4 per minute.

After a vision change, also watch the result, because the detection rate cannot tell a right lane from a wrong one:

```bash
python -m src.vision.annotate_video --input recordings/raw_20261224_002939.mp4 --output recordings/check.mp4 --profile real
```

## 3. Hardware-in-the-loop & safety tests

| Failure | Required reaction | Status |
| :--- | :--- | :--- |
| Crash, Ctrl+C or normal exit | 10 stop-and-center packets in about 0.5 s (FR-8.1) | Implemented, tested with a fake socket |
| WiFi send error | Keep running and retry | Implemented, tested with a fake socket |
| Lane lost | Search at reduced speed, stop after `stop_after_s` (1.0 s) | Implemented, tested |
| No new frame for > 500 ms | Stop and center (FR-8.1) | Implemented in `src/run_real.py` (`stale_frame_stop_s`), tested with a fake camera |

**The real-car program is `python -m src.run_real`** (tests: `tests/test_run_real.py`). It passed Step 9 on the physical car with `python -m src.run_real --no-swing`: 3 recorded runs reached 3+ laps (3 laps in under 60 s), best run 4 consecutive laps in 64 s, two short/aborted runs at 33.9 s and 30.1 s. Details: [RESULTS.md](RESULTS.md). Still do the checklist below before every session. The program:
1. Stops when no new frame arrives for `stale_frame_stop_s` (0.5 s) or the lane is lost for `lost_lane_stop_s` (1.0 s).
2. Stops the car on every exit: `Q`, `ESC`, Ctrl+C or a crash.
3. Uses `SPACE` as the start / stop key.

### Pre-race checklist

Wheels off the ground:
- [ ] Battery full, camera lens clean, computer on the car's WiFi
- [ ] `pytest` passes on this computer
- [ ] Wheel 0 / 50 / 100 % turns left / straight / right
- [ ] Speed 0 % does not turn the wheels, a low speed turns them **forward**
- [ ] Closing the program and Ctrl+C both stop the wheels
- [ ] Covering the lens stops the wheels within about 1 s
- [ ] Switching off WiFi while the wheels turn: measure how long they keep turning. No software on the computer can stop the car without WiFi

On the mat:
- [ ] Car drives straight at wheel 50 %, otherwise correct `steering_trim_byte`
- [ ] Mat is flat, its lines are free, and nothing else pink is in view
- [ ] One person stands ready to pick up the car

## 4. Progressive track testing

**Status (25 December 2026): stages A, B and C completed.** 3 recorded runs reached 3+ laps, each with 3 laps in under 60 s (two short/aborted runs at 33.9 s and 30.1 s). The 4+ clean laps/min target of stage C is not reached yet: the best run took 64 s for 4 laps, and the car still runs wide at the 2nd hairpin.

Go to the next stage only after passing the current one. Change one parameter at a time and record every run.

| Stage | Setup | Pass | If it fails |
| :--- | :--- | :--- | :--- |
| **A. Standby vision** | Speed 0. Push the car around the full lap by hand with the live overlay | Lane found >= 97 %, line on the correct lane everywhere, < 10 ms/frame | Record the video, tune the `real` profile |
| **B. Low speed** | Low `control.speed.max_pct` and `min_turn_pct`, still fast enough that the car does not stall | 3 laps in a row without leaving the lane | Fix steering before adding speed |
| **C. Ramp up** | Raise both speeds by at most 5 points per run | 3 clean laps at every step, up to 4+ clean laps/min | Go back to the last clean setting |

Stop the session if the car does not stop on command, the video freezes, or the lane is lost twice in the same place. Save the fastest **clean** setting in git at once (Gate 4: 1 clean lap in under 60 s). Repeat it with a fresh and a half-empty battery, because the motor gets slower as the voltage drops. Right after a full charge, do a short warm-up run first: the 30.1 s run came at peak voltage.
