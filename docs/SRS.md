# Software Requirements Specification (SRS)
## The Amazing Race — Real-Time Autonomous FPV RC Car

**Version:** 1.0  
**Date:** December 23, 2026  
**Scope:** End-to-end autonomous control system for a WiFi FPV mini RC car on a designated course race track.

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional, non-functional, interface, and verification requirements for the **Autonomous FPV RC Car** software framework. It serves as the single engineering contract between hardware interfacing, computer vision, simulation, control logic, and telemetry recording so every module remains independent, testable, and compliant with the **KISS (Keep It Simple & Fun)** principle.

### 1.2 Scope
The system autonomously drives a budget WiFi FPV RC car around a known indoor race track using only its roof-mounted camera stream, with **no human in the loop**. The system includes:
- Real-time video ingestion and lane-centerline perception.
- Normalized autonomous steering (`Wheel: 0–100%`) and forward throttle (`Speed: 0–100%`) control.
- A calibrated Python FPV simulator reflecting measured physical hardware dynamics.
- Non-blocking telemetry recording (raw video, overlay video, and frame-synchronized CSV).
- Externalized configuration (`config/params.yaml`) enabling tuning without code edits.

**Single-Track Specialization (Instructor-Approved):** Because of severe limitations in the provided low-cost RC hardware (RTSP latency, steering drift, motor deadband, and battery sag), perception thresholds and speed profiles are tuned specifically for the designated course track while strictly maintaining **closed-loop visual feedback** (no blind open-loop timing).

### 1.3 Definitions & Conventions
| Term | Definition |
| :--- | :--- |
| **FPV** | First-Person View — live video feed from the car's roof-mounted camera. |
| **RTSP** | Real-Time Streaming Protocol used to receive live video from the car. |
| **UDP** | User Datagram Protocol used to send low-latency 16-byte control packets. |
| **Wheel (%)** | Normalized steering command in `[0, 100]`: `0%` = full left, `50%` = straight, `100%` = full right (e.g., `55%` = slightly right of center). |
| **Speed (%)** | Normalized forward throttle command in `[0, 100]`: `0%` = stop, `100%` = maximum safe forward drive (no reverse gear). |
| **ROI** | Region of Interest — lower portion of the FPV frame containing the track surface (excluding lab background clutter). |
| **Deadband** | Command range around neutral where the physical motor or steering actuator produces no movement. |

---

## 2. Overall Description

### 2.1 System Architecture & Module Separation
The software is strictly partitioned into five decoupled modules communicating through well-defined data contracts:

```text
+--------------------+     Frame (BGR, ts)     +------------------+
| Hardware / Sim     | ----------------------> | Perception       |
| (Latest-Frame I/O) |                         | (ROI + Lane CV)  |
+--------------------+                         +--------+---------+
          ^                                             |
          | UDP Packet (20 Hz) / Sim Step               | LaneState (offset,
          |                                             | curvature, conf)
+---------+----------+     (wheel%, speed%)    +--------v---------+
| Hardware Driver /  | <---------------------- | Control          |
| Safety Watchdog    |                         | (PD + Speed Map) |
+--------------------+                         +--------+---------+
                                                        |
                                                        v
                                               +------------------+
                                               | Async Recorder   |
                                               | Raw+Overlay+CSV  |
                                               +------------------+
```

### 2.2 Operating Environment & Constraints
- **Host Platform:** Standard student laptop (Windows 10/11 or Linux, Python 3.8+, CPU-only execution required — no mandatory GPU).
- **Target Hardware:** Budget WiFi FPV RC car operating as a WiFi Access Point.
- **Known Hardware Limitations:**
  - RTSP stream buffering and WiFi latency (~150–400 ms end-to-end).
  - Non-linear throttle deadband and battery-voltage speed drop over consecutive runs.
  - Mechanical steering trim offset (commanded center `0x80` may not drive perfectly straight).
  - Overhead lab fluorescent lighting causing specular glare on the pink track mat (solid black boundaries, dashed black centerline).

### 2.3 Assumptions & Dependencies
- The host computer is connected to the car's WiFi AP during physical runs.
- Reverse driving is not required (`Speed >= 0%`).
- All tunable constants reside exclusively in `config/params.yaml` (no hard-coded magic numbers in control or perception logic).

---

## 3. External Interface Requirements

### 3.1 Car Network & Control Protocol (Physical Mode)
- **Car IP Address:** `172.16.11.1` (configurable via `params.yaml`).
- **Video Input (RTSP):** `rtsp://172.16.11.1/live/ch00_1`.
- **Control Output (UDP):** Port `23458`, fixed 16-byte packet based on template `ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`:
  - Byte `9`: Steering byte (`0x40`–`0xC0`, neutral `0x80`).
  - Byte `10`: Throttle byte (`0x80` = stop; forward range mapped from calibrated deadband to safe max).
  - Byte `14`: XOR checksum of bytes `9 ^ 10 ^ 11`.
- **Heartbeat:** Control packets shall be transmitted continuously at **20 Hz** (every 50 ms) to prevent the car's onboard safety timeout from halting the motors.

### 3.2 User Interface
- Real-time OpenCV display window showing the annotated FPV feed (`Wheel: XX%`, `Speed: XX%`, yellow lane centerline, FPS, and mode indicator).
- Keyboard safety overrides: `SPACE` (start / stop a race, stop also centers the steering), `+` / `-` (change the speed scale), `Q` / `ESC` (safe shutdown). Every race is recorded automatically.
- Optional real-time parameter calibration tool (trackbars) saving directly to `config/params.yaml`.

### 3.3 Telemetry Output Files
Each recorded run shall generate a timestamped directory containing:
1. `original.mp4` — Unmodified original video stream at source resolution and frame rate.
2. `overlay.mp4` — Annotated video showing the detected yellow lane centerline and `Wheel%` / `Speed%` text.
3. `commands.csv` — Comma-separated log with exact header:
   `time,frame,wheel,speed`
   recorded at the original video frame rate (one row per processed frame).

---

## 4. Functional Requirements

### FR-1: Low-Latency Video Acquisition
- **FR-1.1:** The system shall support three interchangeable video sources behind a single interface: live RTSP stream, prerecorded video file (offline mode), and simulator camera output.
- **FR-1.2:** In live RTSP mode, a dedicated background reader thread shall continuously drain incoming frames and expose **only the most recent frame** to prevent OpenCV/FFmpeg queue lag.

### FR-2: Hardware Characterization & Mapping
- **FR-2.1:** The system shall provide standalone calibration scripts to measure and record empirical RTSP latency, steering trim offset, throttle deadband, and minimum turning radius into `config/params.yaml`.
- **FR-2.2:** The hardware driver shall map normalized `(wheel%, speed%)` commands to raw UDP bytes using the calibrated trim and deadband parameters.

### FR-3: Real-Time Perception & Visual Overlay
- **FR-3.1:** The perception module shall crop each frame to the configured lower ROI to eliminate background laboratory clutter.
- **FR-3.2:** Using deterministic OpenCV processing, the module shall detect the lane center line (dashed black, with the solid black boundaries as fallback) and output a structured `LaneState`: near lateral error, far lookahead error/curvature, detected centerline points, and detection confidence.
- **FR-3.3:** The module shall gracefully handle dashed-line gaps and temporary line loss on sharp 90°/180° turns by retaining last-known turn direction rather than centering into a wall.
- **FR-3.4:** The module shall render a clean visual overlay drawing the computed centerline in **yellow** and displaying `Wheel: XX%` and `Speed: XX%` on the frame (matching the assignment specification).

### FR-4: Autonomous Control Loop
- **FR-4.1:** The control module shall operate strictly on `LaneState` inputs and produce normalized `(wheel%, speed%)` outputs with zero human intervention.
- **FR-4.2:** Steering shall be computed via a simple, stable closed-loop controller (e.g., PD / dual-lookahead Pure Pursuit) with output clamping and smoothing.
- **FR-4.3:** Forward speed shall be dynamically modulated based on upcoming curvature/steering angle (faster on straight segments, braking early before sharp turns).
- **FR-4.4:** The exact same perception and control code shall run identically against both the simulator and the physical car.

### FR-5: Calibrated FPV Simulator
- **FR-5.1:** The system shall include a lightweight Python FPV simulator built from the actual top-down race mat image.
- **FR-5.2:** The simulator shall generate perspective-projected FPV frames matching the car's camera height, pitch, and field of view.
- **FR-5.3:** The simulator shall inject configurable physical imperfections measured in FR-2: observation/control latency (ms), steering lag/radius, throttle deadband, and lighting/glare perturbations.
- **FR-5.4:** The simulator shall automatically track lap count, lap times, and out-of-lane infractions.

### FR-6: Tuning, Benchmarking & Diagnostics
- **FR-6.1:** The system shall include an automated offline benchmark runner that executes repeated simulation trials (including latency/lighting noise) and reports pass rate, laps per minute, and off-track count.
- **FR-6.2:** The system shall provide a run-summary diagnostic script that distills any physical or simulated run into concise metrics (average FPS, max frame gap, line-loss frames, and failure window snapshot) to support structured engineering debugging. **Status: partial.** The recorder prints duration, frame count, average FPS and dropped frames after each race. Max frame gap, line-loss frames and the failure snapshot are not implemented.

### FR-7: Asynchronous Telemetry Recording
- **FR-7.1:** The recorder shall write `original.mp4`, `overlay.mp4`, and `commands.csv` on a dedicated background worker thread using a bounded queue so disk I/O never stalls the real-time control loop.

### FR-8: Safety & Fail-Safe Behavior
- **FR-8.1:** On program exit, unhandled exception, keyboard interrupt (`Ctrl+C` / `Q` / `ESC`), or video stream loss (>500 ms without a new frame), the system shall immediately send repeated stop-and-center UDP commands (at least 10 packets over ~0.5 s) before closing sockets.

---

## 5. Non-Functional Requirements

| ID | Category | Requirement |
| :--- | :--- | :--- |
| **NFR-1** | **Performance** | Perception + control computation shall complete in **< 10 ms per frame** (≥ 30 FPS processing headroom on a standard laptop CPU). |
| **NFR-2** | **Latency** | Video acquisition shall maintain zero artificial frame-queue buildup in live mode. |
| **NFR-3** | **Reliability** | The physical car must complete at least **1 full lap in < 60 seconds** without leaving the lane (minimum pass), targeting **4+ clean laps/minute**. |
| **NFR-4** | **Usability (KISS)** | Any student with basic Python familiarity shall be able to install dependencies, run the simulator, and tune `params.yaml` within 10 minutes following `README.md`. |
| **NFR-5** | **Maintainability** | Strict separation of concerns across `hardware/`, `perception/`, `control/`, `sim/`, and `recording/`; zero cross-layer coupling. |
| **NFR-6** | **Reproducibility** | Every recorded run shall snapshot the active `params.yaml` alongside its video and CSV outputs so every result is fully traceable. **Status: not met.** Race folders hold the videos and the CSV, but no copy of `params.yaml`. |

---

## 6. Verification & Stage-Gate Acceptance Criteria

Development shall proceed sequentially through four verifiable gates. No stage may begin until the preceding gate passes (one exception was made, see Gate 3):

| Gate | Milestone | Pass Criterion |
| :--- | :--- | :--- |
| **Gate 1** | Hardware Characterization | `config/params.yaml` populated with empirically measured RTSP latency, steering trim, throttle deadband, and safe max speed; live stream runs with minimal stable lag. |
| **Gate 2** | Offline Perception & Overlay | Processing all instructor FPV videos + manual track recordings produces smooth `overlay.mp4` (yellow centerline + `Wheel%`/`Speed%`) at ≥ 30 FPS with no erratic false detections. |
| **Gate 3** | Calibrated Simulation Benchmark | Controller completes **≥ 4 clean laps/min** in the latency-calibrated simulator across 10 randomized perturbation runs with **0 lane departures**.<br>**Status (25 Dec 2026): not met.** 4 laps in 60 s, but 0 clean laps and 4 lane departures. The benchmark uses 2 fixed perturbed runs, not 10 randomized ones. We made an exception and went on to Gate 4 because the pace target, the regression limits and the fail-safe tests passed, and the remaining motor and steering effects could only be measured on the real track. |
| **Gate 4** | Physical Track & Live Demo | **Pass:** ≥ 1 clean lap in < 60 s (tagged in Git immediately). **Target:** Maximize clean laps/min with complete `original.mp4`, `overlay.mp4`, and `commands.csv` artifacts.<br>**Status (25 Dec 2026): achieved** on lap count and time: 3 recorded runs reached 3+ laps, each with 3 laps in < 60 s, best run 4 consecutive laps in 64 s (two short/aborted runs at 33.9 s and 30.1 s). Open: the car still runs wide at the 2nd hairpin. See [RESULTS.md](RESULTS.md). |