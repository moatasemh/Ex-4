# Simulator Validation & Hardware Characterization (Step 4)

## 1. Objective

To ensure that autonomous control loops developed in simulation transfer reliably to the physical RC mini car, the simulator (`src/sim/fpv_sim.py`) was calibrated directly against empirical measurements of the real vehicle's geometry, camera setup, video latency, and control dynamics.

All measured values are centralized in `config/params.yaml`, and both the simulator and the physical hardware driver (`src/hardware/car_io.py`) expose the exact same normalized interface.

---

## 2. Sim-to-Real Parameter Alignment

Every physical parameter in `config/params.yaml` was measured directly using `src/hardware/calibrate.py` and physical instrumentation rather than estimated:

| Parameter | Physical Measurement | Simulator Config (`config/params.yaml`) | Verification Method |
| :--- | :--- | :--- | :--- |
| **Track Mat Size** | 70 × 100 cm | `mat_size_cm: [70, 100]` | Direct ruler measurement |
| **Car Dimensions** | 7.0 × 3.0 cm | `length_cm: 7.0`, `width_cm: 3.0` | Direct ruler measurement |
| **Wheelbase** | 4.0 cm (axle-to-axle) | `wheelbase_cm: 4.0` | Direct ruler measurement |
| **Camera Height** | 4.0 cm above floor | `camera.height_cm: 4.0` | Direct ruler measurement |
| **End-to-End Latency** | 150 ms RTSP video (reduced from 750 ms) | `latency_ms: 170` (+20 ms UDP margin) | Dual stopwatch screenshot comparison |
| **Controllable Top Speed** | 63.3 cm/s at throttle `0xA7` | `max_speed_cm_s: 63.3` | Timed 70 cm straightaway runs |
| **Min Turning Radius** | ~12.0 cm (inner diameter ~20 cm) | `min_turn_radius_cm: 12.0` | Floor-traced full-lock turning circle |
| **Steering Trim** | `+2` raw byte offset | `steering_trim_pct: 0.0` | Compensated in `car_io.py` (`steering_trim_byte: 2`) |
| **Throttle Deadband** | Starts cleanly at `0x81` (stop = `0x80`) | `throttle_deadband_pct: 0.0` | Compensated in `car_io.py` (`throttle_deadband_byte: 0x81`) |

> **Note on Trim & Deadband:** Because `UDPCarDriver` already compensates for steering trim (`+2` bytes) and throttle deadband (`0x81`), the corresponding simulator offsets are set to `0.0` to avoid double-penalizing the simulated car.

---

## 3. Video Pipeline Optimization: Cutting Latency from 750 ms to 150 ms

### Root Cause
Pointing the car's FPV camera at a millisecond stopwatch revealed that standard OpenCV (`cv2.VideoCapture`) introduced **750 ms** of video lag (`00:00:08.10` real time vs. `00:00:07.35` on screen)—even after setting `OPENCV_FFMPEG_CAPTURE_OPTIONS` with `nobuffer` and `low_delay`.

Testing the manufacturer's native mobile app against the same stopwatch showed only **~140 ms** latency, proving the hardware and Wi-Fi link were fast and the bottleneck was OpenCV's default multi-threaded FFmpeg frame buffering.

### Fix & Verification
`LatestFrameReader` in `src/hardware/car_io.py` was refactored to use **PyAV (`av`)** with:
- `rtsp_transport=udp` (with TCP fallback), `fflags=nobuffer`, `flags=low_delay`, `max_delay=0`, and `reorder_queue_size=0`.
- Single-threaded decoding (`thread_count = 1`) to eliminate FFmpeg's internal multi-frame decode queue.
- A dedicated background drain thread that discards stale packets and converts frames to BGR lazily only when `get_frame()` is called.

This reduced measured video latency by **5×**, down to **150 ms** (`00:00:24.35` real time vs. `00:00:24.20` on screen):

![PyAV Low-Latency Stopwatch Verification — 150 ms](../assets/latency_after_150ms.png)

---

## 4. Control Responsiveness & UDP Packet Rate Fix

During initial calibration, the car reacted noticeably slower in `calibrate.py` than in the reference script (`beginner_car_control.py`), despite sending identical 16-byte XOR-checksummed UDP payloads.

Profiling revealed **UDP packet flooding**: the UI loop was transmitting a raw packet on every iteration (~106–530 packets/sec), overwhelming the car's Wi-Fi microcontroller receive buffer.

| Implementation | UDP Send Rate | Responsiveness |
| :--- | :--- | :--- |
| Reference Script (`beginner_car_control.py`) | ~14 packets/sec | Crisp, immediate |
| `calibrate.py` (Before Fix) | 106–530 packets/sec | Sluggish / buffered |
| `UDPCarDriver` (After Fix) | ~22 packets/sec | Crisp, immediate |

**Fix:** `UDPCarDriver` now transmits immediately **only on command changes**, backed by a steady **20 Hz** background heartbeat thread and an automatic 10-packet fail-safe stop sequence on exit.

---

## 5. Vehicle Dynamics Calibration

### Speed Characterization (70 cm Straightaway)
Multiple throttle bytes were timed over a measured 70 cm straight section to verify linearity and choose a controllable top speed ceiling:

| Raw Throttle Byte | Measured Speed (cm/s) | Notes |
| :--- | :--- | :--- |
| `0xC0` | 125.3 cm/s | Too fast for tight 180° turns |
| `0xB4` | 91.4 cm/s | High speed, narrow reaction margin |
| **`0xA7`** | **63.3 cm/s** | **Selected `100%` ceiling (`throttle_max_byte`) — smooth 38-step range from `0x81` to `0xA7`** |

### Turning Radius Measurement
Full-lock steering circles were driven and traced directly on the floor. With a 7 cm car length, the traced inner circle spans ~20 cm in diameter, giving a center-of-vehicle turning radius of **12.0 cm** (`min_turn_radius_cm: 12.0`):

<img src="../assets/turning_radius_measurement.jpeg" alt="Turning Radius Floor Measurement" width="400" />

---

## 6. Unified Sim-to-Real Interface

Both the calibrated simulator and the physical hardware driver conform to the same contract so that the perception and control pipeline built in Step 5 runs identically across both environments:

- **Observation:** `640 × 360` BGR `numpy.ndarray` frames at ~30 FPS, matching the real car's camera height (`4.0 cm`) and track geometry (`70 × 100 cm`).
- **Action Space:** Normalized `(wheel_pct, speed_pct)` in `[0, 100]` (`wheel_pct = 50` is straight, `speed_pct = 0` is full stop; no reverse).
- **Hardware Mapping:** `UDPCarDriver` translates normalized commands into calibrated 16-byte UDP packets with trim, deadband, and safety caps applied transparently.

---

## 7. Step 9 Track Calibration Addendum (25 December 2026)

The measurements above are the Step 4 bench values. Driving on the mat changed two of them for the real car:

| Parameter | Step 4 bench | Step 9 track | Where |
| :--- | :--- | :--- | :--- |
| **Steering trim** | `+2` raw bytes | `+3` raw bytes | `hardware.steering_trim_byte: 3` |
| **Throttle deadband** | Starts at `0x81` (about 0 %) | About 46 % speed under load | `control_real.throttle_deadband_pct: 46` |

The car needs far more throttle to keep moving on the mat than in the bench test. The latency compensation has to know this: otherwise it assumes motion while the car stands still, which caused a steering oscillation of about 3 Hz.

The deadband is set only under `control_real`. The simulator keeps `sim.car.throttle_deadband_pct: 0.0`, so its benchmark results stay comparable. Results: [RESULTS.md](RESULTS.md).
