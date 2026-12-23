# The Amazing Race — Autonomous FPV RC Car

An end-to-end, real-time autonomous driving framework for a budget WiFi FPV RC car.
Built with a **KISS (Keep It Simple & Fun)** architecture so any student—not just CS majors—can connect a car, understand the pipeline, tune parameters without touching code, and run autonomous laps.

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
                      [Async Recorder: Raw MP4 + Overlay MP4 + CSV]
```

- `src/hardware/` — Low-latency RTSP reader, UDP packet builder, safety stop, and calibration scripts.
- `src/perception/` — ROI cropping, lane/centerline extraction, curvature lookahead, and visual overlay.
- `src/control/` — Steering & curvature-based speed controller operating purely on normalized perception outputs.
- `src/sim/` — Top-down to FPV simulator calibrated with real hardware latency and kinematics.
- `src/recording/` — Background thread writing original video, overlay video, and CSV without blocking control.
- `config/params.yaml` — Single source of truth for all tunable thresholds, PID/PD gains, speeds, and trim values.

---

## 5. Quick Start (Manual Sanity Check)

Before running any autonomous code, verify WiFi connectivity and manual driving:

```bash
pip install -r requirements.txt
```

1. Power on the car and connect your computer to the car's WiFi network.
2. Verify the live feed opens in VLC (`Media > Open Network Stream` → `rtsp://172.16.11.1/live/ch00_1`).
3. Run the manual starter tool:

```bash
python tools/beginner_car_control.py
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

## 6. Project Roadmap & Deliverables

- [x] **1. Repository, Problem Definition & Scope** (`README.md`)
- [ ] **2. Software Requirements Specification** (`docs/SRS.md`)
- [ ] **3. Technical Review of FPV Simulators** (`docs/simulator_review.md`)
- [ ] **4. Hardware Characterization & Calibrated Simulator** (`src/hardware/`, `src/sim/`)
- [ ] **5. Simulation Control Loop & Offline Benchmark** (`src/control/`, `tests/`)
- [ ] **6. Real-Video Lane Detection & Overlay Pipeline** (`src/perception/`)
- [ ] **7. Training / Tuning Mechanism & Testing Strategy** (`docs/testing_strategy.md`)
- [ ] **8. Physical Track Runs & Full Telemetry Recording** (Raw + Overlay + CSV)
- [ ] **9. Live Class Demo & Final Results Summary** (`docs/results.md`)