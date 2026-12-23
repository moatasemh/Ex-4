"""Five-minute hardware characterization of the real car.

    python -m src.hardware.calibrate

Each test prints a block to copy into config/params.yaml. Nothing is saved automatically.
"""
import random
import statistics
import time

import cv2
import numpy as np

from src.hardware.car_io import ROOT, LatestFrameReader, UDPCarDriver, clamp, load_config

WINDOW = "Calibration - CLICK HERE"
MENU = """
=== Car calibration (connect to the car's WiFi first) ===
 1  Camera latency
 2  Throttle deadband and max speed
 3  Steering trim and turning radius
 4  Manual drive and video recorder
 Q  Quit"""

# Settings of this tool only; they do not affect how the car drives later.
FLASHES = 5
HOLD_S = 1.5                # how long black / white stays on while measuring its brightness
FLASH_TIMEOUT_S = 3.0
MIN_CONTRAST = 15           # needed brightness difference (0-255) between black and white
SWEEP_LIMIT_BYTE = 0xC0     # highest throttle byte that can be tried in tests 2 and 3
STREAM_LOST_S = 0.5         # docs/SRS.md FR-8.1: stop when no new frame arrives for 500 ms


# ---------------------------------------------------------------- helpers
def read_key(wait_ms=1):
    """Pressed key in lower case, "" if none, "q" for Q / ESC / closed window."""
    code = cv2.waitKey(wait_ms) & 0xFF
    if code == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        return "q"
    return "" if code == 255 else chr(code).lower()


def show(lines, image=None):
    """Show text lines on a copy of the image, or on a dark panel."""
    view = np.full((240, 640, 3), 40, np.uint8) if image is None else image.copy()
    for i, line in enumerate(lines):
        cv2.putText(view, line, (12, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.imshow(WINDOW, view)


def ask_number(prompt, default=None):
    """Positive number typed in the terminal; anything else returns the default."""
    try:
        value = float(input(prompt))
    except ValueError:
        return default
    return value if value > 0 else default


def throttle_key(key, throttle, go, stop, limit=SWEEP_LIMIT_BYTE):
    """Throttle keys shared by tests 2, 3 and 4. Returns the new (throttle, go byte).

    W drives at the go byte at once. + / - change the go byte: a moving car follows
    immediately, a stopped car stays stopped until W.
    """
    if key == " ":
        return stop, go
    if key == "w":
        return go, go
    go = clamp(go + (1 if key in "+=" else -1), stop + 1, limit)
    return (go if throttle > stop else stop), go


def print_paste(*lines):
    print("\n--- copy into config/params.yaml ---")
    print("\n".join(lines) if lines else "(nothing was measured)")


# ---------------------------------------------------------- 1: camera latency
def test_latency(cfg):
    with LatestFrameReader(cfg) as camera:
        while True:  # aim first
            frame, _ = camera.get_frame()
            show(["Fill the camera's view with this window", "SPACE start | Q back"], frame)
            key = read_key()
            if key == "q":
                return
            if key == " " and frame is not None:
                break

        w, h = camera.size
        black, white = np.zeros((h, w, 3), np.uint8), np.full((h, w, 3), 255, np.uint8)

        def watch(image, seconds, until=lambda level: False):
            """Show image; return (brightness, delay) of the first new frame that passes
            `until`, or (last brightness, None) when the time is over."""
            cv2.imshow(WINDOW, image)
            cv2.waitKey(1)  # draws the window
            shown, seen, level = time.perf_counter(), 0.0, None
            while time.perf_counter() - shown < seconds:
                frame, stamp = camera.get_frame()
                if stamp > max(seen, shown):
                    level, seen = float(frame.mean()), stamp
                    if until(level):
                        return level, stamp - shown
                if read_key(1) == "q":
                    raise KeyboardInterrupt
            return level, None

        dark, _ = watch(black, HOLD_S)
        bright, _ = watch(white, HOLD_S)
        if dark is None or bright is None or bright - dark < MIN_CONTRAST:
            print(f"Flash not visible (black={dark}, white={bright}). "
                  "Move the camera closer, dim the room, and retry.")
            return
        middle = (dark + bright) / 2

        delays = []
        for i in range(FLASHES):
            watch(black, HOLD_S + random.random() / 2)  # random wait: not in step with the camera
            level, _ = watch(black, FLASH_TIMEOUT_S, lambda v: v < middle)
            _, delay = watch(white, FLASH_TIMEOUT_S, lambda v: v > middle)
            if level is None or level >= middle or delay is None:
                print(f"flash {i + 1}: missed")
                continue
            delays.append(delay * 1000)
            print(f"flash {i + 1}: {delays[-1]:.0f} ms")

    if not delays:
        return print_paste()
    mean, median = statistics.mean(delays), statistics.median(delays)
    print(f"mean {mean:.0f} ms, median {median:.0f} ms")
    print_paste("sim:", f"  latency_ms: {median:.0f}  # median of {len(delays)} flashes, video only")


# ------------------------------------------- 2: throttle deadband and max speed
def test_throttle(cfg):
    stop = cfg["hardware"]["throttle_stop"]
    distance = ask_number("Distance between your two floor marks in cm [50]: ", 50.0)
    throttle, go = stop, cfg["hardware"]["throttle_deadband_byte"]
    deadband = started = result = None
    with UDPCarDriver(cfg) as car:
        while True:
            car.send_raw(car.straight, throttle)
            timer = "running..." if started else (
                f"{result[1]:.1f} cm/s at 0x{result[0]:02X}" if result else "-")
            show([f"Throttle: 0x{throttle:02X}   Go byte: 0x{go:02X}",
                  f"Deadband: {f'0x{deadband:02X}' if deadband else '-'}   Speed: {timer}",
                  "W go | SPACE STOP | + / - go byte one step",
                  "B  mark this byte as the first one that moves cleanly",
                  f"T  at first mark, T again at second mark ({distance:g} cm)",
                  "Do the last timed run at your chosen MAX speed",
                  "Q  finish"])
            key = read_key()
            if key == "q":
                break
            elif key and key in "+=-_ w":
                started = None  # speed changed: a running measurement is no longer valid
                throttle, go = throttle_key(key, throttle, go, stop)
            elif key == "b" and throttle > stop:
                deadband = throttle
            elif key == "t" and started:
                result = (throttle, distance / (time.perf_counter() - started))
                started, throttle = None, stop  # finished: stop the car too
                print(f"0x{result[0]:02X}: {result[1]:.1f} cm/s")
            elif key == "t" and throttle > stop:
                started = time.perf_counter()

    if deadband and result and result[0] <= deadband:
        print("WARNING: the timed run must be faster than the deadband byte. Please repeat it.")
    hardware, sim = [], []
    if deadband:
        top = result[0] if result else cfg["hardware"]["throttle_max_byte"]
        raw = (deadband - stop) / max(1, top - stop) * 100
        hardware.append(f"  throttle_deadband_byte: 0x{deadband:02X}")
        sim.append(f"    throttle_deadband_pct: 0  # raw deadband is {raw:.0f}%, car_io.py skips it")
    if result:
        hardware.append(f"  throttle_max_byte: 0x{result[0]:02X}")
        sim.append(f"    max_speed_cm_s: {result[1]:.1f}")
    print_paste(*(["hardware:"] + hardware + ["sim:", "  car:"] + sim if hardware else []))


# ------------------------------------------- 3: steering trim and turning radius
def test_steering(cfg):
    hw = cfg["hardware"]
    center, left, right = hw["steering_center"], hw["steering_min"], hw["steering_max"]
    trim, step = hw["steering_trim_byte"], hw["steering_step_byte"]
    throttle, go = hw["throttle_stop"], hw["throttle_deadband_byte"]
    trim_keys = {"a": -step, "d": step, ",": -1, ".": 1}
    lock = None  # None = straight, otherwise the full-lock byte
    with UDPCarDriver(cfg) as car:
        while True:
            steering = center + trim if lock is None else lock
            car.send_raw(steering, throttle)
            show([f"Steering: 0x{steering:02X}  Trim: {trim:+d}  Throttle: 0x{throttle:02X}  Go: 0x{go:02X}",
                  "W go | SPACE STOP | + / - go byte (raise it if the car stalls)",
                  "A / D  trim left / right until straight |  , / .  fine trim",
                  "L / R  hold full left / right lock | C straight again",
                  "Measure the circle at the middle of the rear axle",
                  "Q  finish, then type the circle diameters"])
            key = read_key()
            if key == "q":
                break
            elif key and key in "+=-_ w":
                throttle, go = throttle_key(key, throttle, go, hw["throttle_stop"])
            elif key in trim_keys:
                trim = clamp(trim + trim_keys[key], left - center, right - center)
                lock = None
            elif key and key in "lrc":
                lock = {"l": left, "r": right, "c": None}[key]

    cv2.destroyAllWindows()
    circles = [ask_number(f"{side} circle diameter in cm (Enter = skip): ")
               for side in ("Left", "Right")]
    radii = [d / 2 for d in circles if d]
    pct = trim / (right - center) * 50
    lines = ["hardware:", f"  steering_trim_byte: {trim}", "sim:", "  car:",
             f"    steering_trim_pct: 0.0  # measured trim is {pct:+.1f}%, car_io.py applies it"]
    if radii:
        lines.append(f"    min_turn_radius_cm: {max(radii):.1f}  # the wider of the measured sides")
    print_paste(*lines)


# ------------------------------------------------ 4: manual drive and recorder
def manual_drive(cfg):
    """Drives in raw bytes, with the same steps as beginner_car_control.py."""
    hw = cfg["hardware"]
    stop, go = hw["throttle_stop"], hw["throttle_deadband_byte"]
    turns = {"a": -hw["steering_step_byte"], "d": hw["steering_step_byte"]}
    throttle, seen, writer = stop, 0.0, None
    with LatestFrameReader(cfg) as camera, UDPCarDriver(cfg) as car:
        steering = car.straight
        try:
            while True:
                frame, stamp = camera.get_frame()
                lost = time.perf_counter() - stamp > STREAM_LOST_S
                if lost:
                    throttle = stop
                if writer and stamp != seen:
                    writer.write(frame)  # the clean frame; text goes on a copy
                seen = stamp
                show([f"Steering: 0x{steering:02X}  Throttle: 0x{throttle:02X}  Go: 0x{go:02X}"
                      f"  FPS: {camera.fps:.0f}"
                      + ("  REC" if writer else "") + ("  NO VIDEO - STOPPED" if lost else ""),
                      "W go | S/SPACE stop | +/- go byte | A/D steer | C center | X stop+center",
                      "R record | P photo | Q back"], frame)
                key = read_key()
                if key == "q":
                    break
                elif key in turns:
                    steering = clamp(steering + turns[key], hw["steering_min"], hw["steering_max"])
                elif key and key in "+=-_ w":
                    throttle, go = throttle_key(key, throttle, go, stop, hw["throttle_max_byte"])
                elif key and key in "csx":
                    steering = car.straight if key in "cx" else steering
                    throttle = stop if key in "sx" else throttle
                elif key == "p" and frame is not None:
                    path = ROOT / "assets" / "sample_fpv.png"
                    print(("Saved " if cv2.imwrite(str(path), frame) else "FAILED to save ") + str(path))
                elif key == "r" and writer:
                    writer.release()
                    writer = None
                    print("Recording saved")
                elif key == "r" and camera.fps == 0:
                    print("Still measuring the camera FPS, press R again in a moment")
                elif key == "r":
                    path = ROOT / "recordings" / time.strftime("raw_%Y%m%d_%H%M%S.mp4")
                    path.parent.mkdir(exist_ok=True)
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             camera.fps, camera.size)
                    print(("Recording " if writer.isOpened() else "FAILED to record ") + str(path))
                    writer = writer if writer.isOpened() else None
                car.send_raw(steering, throttle)  # right after the key, not after the next frame
        finally:
            if writer:
                writer.release()


def main():
    tests = {"1": test_latency, "2": test_throttle, "3": test_steering, "4": manual_drive}
    while True:
        print(MENU)
        choice = input("Choose: ").strip().lower()
        if choice == "q":
            break
        if choice not in tests:
            continue
        try:
            tests[choice](load_config())  # reloaded each time, so pasted values apply at once
        except ConnectionError as error:
            print(error)
        except KeyboardInterrupt:
            print("Test cancelled")
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
