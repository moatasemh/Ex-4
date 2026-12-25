"""Drive the real car and record every race (Step 9). Connect to the car's WiFi first.

    python -m src.run_real                       start at control_real.speed_scale
    python -m src.run_real --speed-scale 0.5     slower
    python -m src.run_real --no-swing            follow the lane center in turns, no wide line

SPACE start / stop a race | + - (or ] [) speed | Q or ESC quit
Every race gets its own folder with original.mp4, overlay.mp4 and commands.csv.
"""
import argparse
import copy
import time
from collections import deque

import cv2
import numpy as np

from src.control.controller import Controller
from src.hardware.car_io import clamp, load_config
from src.hardware.real_env import RealCarEnv
from src.recording.race_recorder import RaceRecorder
from src.vision.lane_detector import DARK, FONT, GREEN, RED, WHITE, YELLOW, LaneDetector

TITLE = "Race Runner - CLICK HERE"
STANDBY, AUTO = "STANDBY", "AUTO"
FROZEN, LOST = "VIDEO FROZEN - STOPPED", "LANE LOST - STOPPED"
QUIT_KEYS, SPACE = (27, ord("q"), ord("Q")), ord(" ")
FASTER_KEYS, SLOWER_KEYS = tuple(map(ord, "+=]")), tuple(map(ord, "-_["))

# Used for anything missing in control_real. Tune there, not here.
SAFE_DEFAULTS = {"speed_scale": 0.7, "speed_scale_step": 0.05, "speed_scale_min": 0.3,
                 "speed_scale_max": 1.2, "stale_frame_stop_s": 0.5, "lost_lane_stop_s": 1.0,
                 "restart_lock_s": 1.0, "min_frame_dt_s": 0.015}


def real_config(config, speed_scale=None, swing=True):
    """Copy of the config in which `control` and the car model hold the real-car values."""
    config = copy.deepcopy(config)
    real = {**SAFE_DEFAULTS, **(config.get("control_real") or {})}
    if speed_scale is not None:
        real["speed_scale"] = speed_scale
    steering = config["control"]["steering"]
    steering["outside_cm"] = real.get("outside_cm", steering["outside_cm"]) if swing else 0.0
    for section, keys in ((config["control"]["speed"], ("max_pct", "min_turn_pct")),
                          (config["sim"]["car"], ("max_speed_cm_s", "throttle_deadband_pct"))):
        section.update({key: real[key] for key in keys if key in real})
    lost = config["control"]["lost"]
    lost["speed_pct"] = real.get("lost_speed_pct", lost["speed_pct"])
    config["control_real"] = real
    return config


class RaceRunner:
    """The state machine. step() handles the newest frame, on_key() the keyboard."""

    def __init__(self, env, config, out_dir, profile="real", clock=time.perf_counter):
        self.env, self.config, self.out_dir, self.clock = env, config, out_dir, clock
        self.real = config["control_real"]
        self.detector = LaneDetector(config, profile)
        self.controller = Controller(config)
        # In STANDBY the car stands still: there is no own motion to compensate for.
        self.preview = Controller(config, latency_s=0.0)
        self.full_speeds = copy.deepcopy(config["control"])
        self.set_speed_scale(self.real["speed_scale"])

        self.mode, self.warning, self.recorder = STANDBY, "", None
        self.last_id, self.last_stamp = None, -np.inf  # newest frame that was processed
        self.race_start = self.lost_since = None
        self.locked_from = -np.inf                     # SPACE cannot start a race right after this
        self.stamps = deque(maxlen=config["recording"]["fps_window_frames"])
        self.fps = 0.0                                 # rate of the frames that get recorded
        self.scene = None                              # what the window shows

    def set_speed_scale(self, value):
        """Scales the controller's own speeds, not its output: its latency compensation has
        to know the speed that is really sent."""
        self.speed_scale = round(clamp(value, self.real["speed_scale_min"],
                                       self.real["speed_scale_max"]), 2)
        for section, key in (("speed", "max_pct"), ("speed", "min_turn_pct"), ("lost", "speed_pct")):
            self.config["control"][section][key] = self.full_speeds[section][key] * self.speed_scale

    # -------------------------------------------------------- state machine
    def start(self):
        if self.is_stale() or self.fps == 0:
            return  # no live video, or its FPS is not measured yet: the banner says so
        self.recorder = RaceRecorder(self.out_dir, self.fps, self.detector.size,
                                     self.config["recording"]["queue_frames"])
        self.detector.reset()  # forget turns that were seen while the car was carried around
        self.controller.reset()
        self.race_start = self.lost_since = None
        self.mode, self.warning = AUTO, ""

    def halt(self, warning=""):
        """Stop the car first, then everything else."""
        self.env.stop()
        self.mode, self.warning = STANDBY, warning
        self.close_recording()
        self.preview.reset()
        self.stamps.clear()  # the pause would spoil the FPS measurement
        self.locked_from = self.clock()

    def close_recording(self):
        if self.recorder:
            self.recorder.close()
            self.recorder = None

    def shutdown(self):
        try:
            self.env.stop()
        finally:
            self.close_recording()

    def on_key(self, key):
        if key == SPACE and self.mode == AUTO:
            self.halt()
        elif key == SPACE:
            # A held key repeats, and SPACE may be hit just after a fail-safe stop. Neither
            # may start the car: SPACE has to be left alone for a moment first.
            locked = self.clock() - self.locked_from < self.real["restart_lock_s"]
            if locked:
                self.locked_from = self.clock()
            else:
                self.start()
        elif key in FASTER_KEYS:
            self.set_speed_scale(self.speed_scale + self.real["speed_scale_step"])
        elif key in SLOWER_KEYS:
            self.set_speed_scale(self.speed_scale - self.real["speed_scale_step"])

    def is_stale(self):
        return self.clock() - self.last_stamp > self.real["stale_frame_stop_s"]

    # ----------------------------------------------------------- one frame
    def step(self):
        """Handle the newest frame. Returns the picture to show, or None if nothing changed."""
        frame, stamp = self.env.get_frame(), self.env.timestamp
        # Counted from the last PROCESSED frame, so a program that was stuck stops as well.
        was_stale = self.is_stale()
        if was_stale and self.mode == AUTO:
            self.halt(FROZEN)
        if self.env.frame_id != self.last_id:
            self._process(frame, stamp, was_stale)
        elif not was_stale:
            return None
        return self.draw()

    def _process(self, frame, stamp, was_stale):
        if was_stale:
            self.stamps.clear()
        self.stamps.append(stamp)
        if len(self.stamps) == self.stamps.maxlen:
            self.fps = (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0])
        # Frames can arrive in bursts; a tiny dt would blow up the steering derivative.
        dt = 1 / self.config["sim"]["fps"] if was_stale else stamp - self.last_stamp
        dt = max(dt, self.real["min_frame_dt_s"])
        self.last_id, self.last_stamp = self.env.frame_id, stamp

        lane = self.detector.detect(frame)
        if self.mode == AUTO and self._lane_lost_too_long(lane, stamp):
            self.halt(LOST)
        if self.mode == STANDBY:
            self.env.send_command(50, 0)
            wheel, speed = self.preview.update(lane, dt)
            self.scene = frame, lane, wheel, speed, self.preview.target_cm
            return
        wheel, speed = self.controller.update(lane, dt)
        self.env.send_command(wheel, speed)
        self.scene = frame, lane, wheel, speed, self.controller.target_cm
        if self.race_start is None:
            self.race_start = stamp
        self.recorder.add(stamp - self.race_start, frame, self.draw(), wheel, speed)

    def _lane_lost_too_long(self, lane, stamp):
        if lane.valid:
            self.lost_since = None
            return False
        if self.lost_since is None:
            self.lost_since = stamp
        return stamp - self.lost_since > self.real["lost_lane_stop_s"]

    # ------------------------------------------------------------- picture
    def draw(self):
        view = self.detector.draw_overlay(*self.scene)
        seconds = self.last_stamp - self.race_start if self.mode == AUTO else 0.0
        driving = self.mode == AUTO
        panel = view[8:112, 400:632]
        panel[:] = cv2.addWeighted(panel, 0.35, np.full_like(panel, DARK), 0.65, 0)
        for y, text, color in ((34, f"{self.mode}  {seconds:.1f} s", GREEN if driving else YELLOW),
                               (66, f"{self.fps:.1f} FPS", WHITE),
                               (98, f"Speed scale {self.speed_scale:.2f}", WHITE)):
            cv2.putText(view, text, (410, y), FONT, 0.6, color, 2, cv2.LINE_AA)
        if not driving:
            cv2.putText(view, "preview only: car gets speed 0", (18, 130), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
            hint = "STANDBY - Press SPACE to START RACE"
            if self.is_stale():
                hint = "STANDBY - waiting for live video"
            elif self.fps == 0:
                hint = "STANDBY - measuring camera FPS..."
            self._banner(view, hint, 350, DARK, YELLOW)
            if self.warning:
                self._banner(view, self.warning, 312, RED, WHITE)
        return view

    @staticmethod
    def _banner(view, text, y, background, color):
        cv2.rectangle(view, (0, y - 26), (view.shape[1], y + 9), background, cv2.FILLED)
        width = cv2.getTextSize(text, FONT, 0.8, 2)[0][0]
        cv2.putText(view, text, ((view.shape[1] - width) // 2, y), FONT, 0.8, color, 2, cv2.LINE_AA)


def run(runner):
    """Window and keyboard loop. However it ends, the car is stopped and the files are closed."""
    try:
        while True:
            view = runner.step()
            if view is not None:
                cv2.imshow(TITLE, view)
            key = cv2.waitKey(1) & 0xFF
            if key in QUIT_KEYS or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            runner.on_key(key)
    finally:
        runner.shutdown()


def main():
    base = load_config()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speed-scale", type=float, help="factor on all speeds, 0.3 to 1.2")
    parser.add_argument("--no-swing", action="store_true", help="do not drive wide in turns")
    parser.add_argument("--out-dir", default=base["recording"]["out_dir"],
                        help="races are saved in new folders in here")
    args = parser.parse_args()

    config = real_config(base, args.speed_scale, swing=not args.no_swing)
    try:
        with RealCarEnv(config, config["control_real"]["stale_frame_stop_s"]) as env:
            run(RaceRunner(env, config, args.out_dir))
    except ConnectionError as error:
        raise SystemExit(str(error))
    except KeyboardInterrupt:
        print("Stopped with Ctrl+C")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
