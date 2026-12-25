# The Amazing Race — Autonomous FPV RC Car

An end-to-end, real-time autonomous driving framework for a budget WiFi FPV RC car.
Built with a **KISS (Keep It Simple & Fun)** architecture so any student—not just CS majors—can connect a car, understand the pipeline, tune parameters without touching code, and run autonomous laps.

> **Verified result: 4 consecutive laps in 64 s.** 3 recorded runs reached 3+ laps, each with 3 laps in under 60 s (two short/aborted runs at 33.9 s and 30.1 s). 41/41 tests passing, `sim_score` 27.68. Details: [docs/RESULTS.md](docs/RESULTS.md)
>
> **Known limit:** the car runs slightly wide over the outer line at the 2nd hairpin, so these are completed laps, not laps without a lane departure.

## Live Track Demo

[![Phone view: 4 laps in 64 s](https://img.shields.io/badge/%E2%96%B6_Phone_View-4_Laps_%2F_64_s-e91e63?style=for-the-badge)](./assets/track_demo.mp4)
[![Car FPV overlay HUD](https://img.shields.io/badge/%E2%96%B6_Car_FPV-Overlay_HUD-2196f3?style=for-the-badge)](./assets/race_overlay_4laps.mp4)
[![Original FPV video](https://img.shields.io/badge/%E2%96%B6_Original-FPV_Video-4caf50?style=for-the-badge)](./assets/race_original_4laps.mp4)
[![Commands CSV](https://img.shields.io/badge/CSV-Wheel_%26_Speed-ff9800?style=for-the-badge)](./assets/race_commands_4laps.csv)

All four files show the same 4-lap run:

| File | Content |
| :--- | :--- |
| [`race_original_4laps.mp4`](./assets/race_original_4laps.mp4) | Original camera video |
| [`race_overlay_4laps.mp4`](./assets/race_overlay_4laps.mp4) | Same race with the lane center, `Wheel%` and `Speed%` |
| [`race_commands_4laps.csv`](./assets/race_commands_4laps.csv) | `time,frame,wheel,speed`, one row per video frame |
| [`track_demo.mp4`](./assets/track_demo.mp4) | Phone view of the track, recorded before class |

Run it on the car (connect to the car's WiFi first):

```bash
python -m src.run_real --no-swing
```

`SPACE` starts and stops a race, `+` / `-` change the speed, `Q` / `ESC` quit. Right after a full battery charge, do a short warm-up run first.

---

## 1. Problem Definition

Given a live First-Person View (FPV) video stream from a roof-mounted WiFi camera on a mini RC car, build a fully autonomous, real-time control loop (no human in the loop) that:

1. Detects the lane center line in real time from the camera feed.
2. Computes normalized steering (`Wheel: 0–100%`, where `50%` is straight and `>50%` steers right) and throttle (`Speed: 0–100%`, forward only) commands.
3. Drives the physical RC car around the race track for as many clean laps as possible within **1 minute**, without leaving the lane.

### Success Criteria
- **Minimum pass requirement:** Complete at least **1 full lap** in under **60 seconds** while staying inside the lane.
- **Performance target:** Maximize the number of clean laps per minute (targeting **4+ laps/min**) with full telemetry recording (raw video, annotated overlay video, and frame-synchronized CSV).

---

## 2. Project Scope

### In Scope
- **Single-Track Specialization (Instructor-Approved):** Due to severe hardware constraints of the provided budget RC cars (high RTSP latency, steering deadband/drift, and voltage-dependent motor speed), the perception and control parameters are explicitly optimized for the designated course race mat using **closed-loop visual feedback** (never blind open-loop timing).
- **Hardware Interface & Characterization:** Standalone UDP drive controller (16-byte protocol with XOR checksum and 20 Hz heartbeat), low-latency RTSP frame grabber (always dropping stale frames), and empirical hardware profiling (latency, deadband, steering trim, turning radius).
- **Real-Time Computer Vision & Overlay:** Lightweight, deterministic OpenCV lane-center detection (`<10 ms/frame`) that draws the yellow centerline and live `Wheel%` / `Speed%` overlay on both recorded videos and live streams.
- **Calibrated FPV Simulator:** A lightweight Python FPV simulator modeled on the actual race mat that injects measured hardware latency and steering constraints so controllers can be developed and benchmarked offline before touching the physical car.
- **Automated Telemetry & Benchmarking:** Non-blocking recording of:
  - Raw camera video
  - Annotated overlay video
  - Frame-rate-matched CSV log (`time, frame, wheel, speed`)

### Out of Scope
- Multi-track generalization across arbitrary unseen environments or outdoor lighting.
- Reverse gear, obstacle avoidance, or multi-car racing.
- Heavy deep-learning models (e.g., end-to-end neural networks or monocular depth estimation) that introduce unnecessary latency and violate the KISS principle for this track.

---

## 3. Hardware & Track Gallery

<!--
  HOW TO ADD YOUR IMAGES:
  Save your photos inside the `assets/` folder with these exact names
  (or update the `src="..."` paths below to match your filenames):
    1. assets/car.jpg        -> Photo of your physical FPV RC car
    2. assets/track.jpg      -> Top-down photo of the race track
    3. assets/sample_fpv.png -> Screenshot from the car's camera (press 'P' in beginner_car_control.py)
-->

<table>
  <tr>
    <td align="center">
      <strong>The FPV RC Car</strong><br>
      <img src="assets/fpv_car_toy.jpeg" alt="FPV RC Car" width="280">
    </td>
    <td align="center">
      <strong>Race Track (Top-Down)</strong><br>
      <img src="assets/track.jpeg" alt="Race Track Top-Down View" width="280">
    </td>
  </tr>
</table>

### Default Network & Protocol Parameters

| Parameter | Default Value | Notes |
| :--- | :--- | :--- |
| Car IP | `172.16.11.1` | Car hosts its own WiFi AP |
| Control Port | `23458` (UDP) | 16-byte command packet + XOR checksum, 20 Hz heartbeat |
| Video Stream | `rtsp://172.16.11.1/live/ch00_1` | Live FPV camera feed |

> **Known Hardware Limitations Accounted For:** RTSP stream buffering delay (~150–400 ms), non-linear motor deadband, steering center offset (trim), and battery voltage sag over consecutive runs.

---

## 4. System Architecture (Separation of Concerns)

To keep debugging fast and prevent tangled code, the system is strictly split into five independent modules controlled by a single configuration file (`config/params.yaml`):

```text
[RTSP Camera / Sim] ──▶ [Perception] ──▶ [Controller] ──▶ [UDP Car / Sim]
                             │                │
                             ▼                ▼
                      [Async Recorder: Original MP4 + Overlay MP4 + CSV]
```

- `src/hardware/` — Low-latency RTSP reader, UDP packet builder, safety stop, and calibration scripts.
- `src/vision/` — Lane/centerline extraction, curvature lookahead, and visual overlay.
- `src/control/` — Steering & curvature-based speed controller operating purely on normalized perception outputs.
- `src/sim/` — Top-down to FPV simulator calibrated with real hardware latency and kinematics.
- `src/recording/` — Background thread writing original video, overlay video, and CSV without blocking control.
- `config/params.yaml` — Single source of truth for all tunable thresholds, PID/PD gains, speeds, and trim values.

---

## 5. Quick Start

```bash
pip install -r requirements.txt
```

### Run the Simulator (no car needed)

```bash
python -m src.sim.run_auto
```

The car drives the simulated track on its own. `Q` quits, `R` resets.

### Manual Sanity Check (with the car)

Before running any autonomous code on the car, verify WiFi connectivity and manual driving:

1. Power on the car and connect your computer to the car's WiFi network.
2. Verify the live feed opens in VLC (`Media > Open Network Stream` → `rtsp://172.16.11.1/live/ch00_1`).
3. Run the manual starter tool:

```bash
python src/beginner_car_control.py
```

Click the video window (English keyboard layout) to drive:

| Key | Action |
| :--- | :--- |
| `W` / `S` | Drive forward / backward |
| `A` / `D` | Steer left / right |
| `C` | Center steering |
| `SPACE` | Stop throttle (keep steering) |
| `X` | Full stop + center steering |
| `P` | Save camera screenshot to `assets/` |
| `Q` / `ESC` | Quit safely (stops the car first) |

---

## 6. Assignment Steps & Documentation

- [x] **1. Repository, Problem Definition & Scope** ([README.md](README.md))
- [x] **2. Software Requirements Specification** ([docs/SRS.md](docs/SRS.md))
- [x] **3. Technical Review of FPV Simulators** ([docs/simulator_review.md](docs/simulator_review.md))
- [x] **4. Hardware Characterization & Calibrated Simulator** ([docs/SIMULATOR_VALIDATION.md](docs/SIMULATOR_VALIDATION.md))
- [x] **5. Modular Control Loop** (`src/control/`, `src/sim/run_auto.py`)
- [x] **6. Real-Video Lane Detection & Overlay** (`src/vision/`)
- [x] **7. Training Mechanism & Benchmark** ([docs/TRAINING_AND_BENCHMARK.md](docs/TRAINING_AND_BENCHMARK.md))
- [x] **8. Testing Strategy** ([docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md))
- [x] **9. Physical Track Runs & Recording** (`src/run_real.py`, `src/recording/`; [original](./assets/race_original_4laps.mp4), [overlay](./assets/race_overlay_4laps.mp4), [CSV](./assets/race_commands_4laps.csv))
- [ ] **10. Recorded demo in class** (in-class demo to be recorded live; [track_demo.mp4](./assets/track_demo.mp4) is the pre-class track recording)
- [x] **11. Conclusion & Results** ([docs/RESULTS.md](docs/RESULTS.md))
