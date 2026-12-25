"""Offline checks of the real-car race runner: no car, no network, no window, no recordings."""
import copy
import csv
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so that plain `pytest` finds the src folder

from src import run_real
from src.control.interfaces import CarEnvironment
from src.hardware import car_io, real_env
from src.run_real import AUTO, FROZEN, LOST, SPACE, STANDBY, RaceRunner, real_config

FPS = 25.0
BLACK = np.zeros((360, 640, 3), np.uint8)  # no lane


class FakeEnv(CarEnvironment):
    """A camera and car on a clock that the test moves by hand."""

    def __init__(self, frame):
        self.frame, self.now, self.timestamp, self.frame_id = frame, 100.0, 0.0, 0
        self.log = []  # (wheel, speed) or "stop"

    def clock(self):
        return self.now

    def get_frame(self):
        return self.frame

    def send_command(self, wheel_pct, speed_pct):
        self.log.append((wheel_pct, speed_pct))

    def stop(self):
        self.log.append("stop")

    def new_frame(self):
        self.now += 1 / FPS
        self.timestamp, self.frame_id = self.now, self.frame_id + 1

    def top_speed(self):
        return max(c[1] for c in self.log if c != "stop")


@pytest.fixture
def base():
    return yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def env(base):
    photo = cv2.imread(str(ROOT / "assets" / "sample_fpv.png"))
    return FakeEnv(cv2.resize(photo, tuple(base["sim"]["camera"]["size"])))


@pytest.fixture
def runner(env, base, tmp_path):
    base["recording"]["fps_window_frames"] = 10
    runner = RaceRunner(env, real_config(base), tmp_path, clock=env.clock)
    yield runner
    runner.close_recording()


def drive(runner, frames):
    for _ in range(frames):
        runner.env.new_frame()
        runner.step()


def start_race(runner, frames=20):
    drive(runner, 12)
    runner.on_key(SPACE)
    assert runner.mode == AUTO
    drive(runner, frames)
    assert runner.mode == AUTO and runner.env.log[-1][1] > 0


def read_race(folder):
    """Decodes with PyAV: cv2.VideoCapture of OpenCV 5.0.0 on Windows skips the first frame."""
    counts = []
    for name in ("original.mp4", "overlay.mp4"):
        with av.open(str(folder / name)) as video:
            assert float(video.streams.video[0].average_rate) == pytest.approx(FPS, abs=0.1)
            sizes = [(frame.width, frame.height) for frame in video.decode(video=0)]
        assert set(sizes) == {(640, 360)}
        counts.append(len(sizes))
    text = (folder / "commands.csv").read_text(encoding="utf-8")
    return counts, text, list(csv.DictReader(text.splitlines()))


# -------------------------------------------------------- state machine
def test_standby_never_sends_speed(runner, env):
    drive(runner, 40)
    assert runner.scene[3] > 0  # the preview does show a speed ...
    assert env.log == [(50, 0)] * 40  # ... that is never sent
    assert not list(runner.out_dir.iterdir())  # and nothing is recorded


def test_space_starts_and_stops_a_race(runner, env):
    start_race(runner)
    runner.on_key(SPACE)
    assert runner.mode == STANDBY and env.log[-1] == "stop" and runner.recorder is None
    sent = len(env.log)
    drive(runner, 10)
    assert env.log[sent:] == [(50, 0)] * 10


def test_no_start_before_fps_is_known_or_without_video(runner, env):
    drive(runner, 3)
    runner.on_key(SPACE)
    assert runner.mode == STANDBY
    drive(runner, 10)
    env.now += 0.6
    runner.on_key(SPACE)
    assert runner.mode == STANDBY and env.top_speed() == 0


def test_held_or_late_space_does_not_restart_the_car(runner, env):
    start_race(runner)
    runner.on_key(SPACE)
    for _ in range(60):  # key repeat for more than two seconds
        drive(runner, 1)
        runner.on_key(SPACE)
        assert runner.mode == STANDBY
    drive(runner, int(1.1 * FPS))  # released for a second: a new press works again
    runner.on_key(SPACE)
    assert runner.mode == AUTO


# ----------------------------------------------------------- fail-safes
def test_frozen_video_stops_the_car(runner, env):
    start_race(runner)
    env.now += 0.45
    runner.step()
    assert runner.mode == AUTO  # a short gap is normal
    env.now += 0.06
    view = runner.step()
    assert env.log[-1] == "stop" and runner.mode == STANDBY and runner.recorder is None
    assert runner.warning == FROZEN
    assert (view == run_real.RED).all(axis=2).sum() > 5000  # red banner
    drive(runner, 20)  # the video comes back: the car must not
    assert runner.mode == STANDBY and env.log[-1] == (50, 0)


def test_stuck_program_stops_the_car(runner, env):
    """The camera kept running but nobody looked at it: the next frame is new, still stop."""
    start_race(runner)
    env.now += 0.6
    env.new_frame()
    runner.step()
    assert "stop" in env.log and runner.mode == STANDBY and runner.warning == FROZEN


def test_lost_lane_stops_the_car(runner, env):
    start_race(runner)
    lane_frame, env.frame = env.frame, BLACK
    drive(runner, int(0.9 * FPS))
    assert runner.mode == AUTO
    env.frame = lane_frame  # seen again: the time starts from zero
    drive(runner, 2)
    env.frame = BLACK
    drive(runner, int(0.9 * FPS))
    assert runner.mode == AUTO
    drive(runner, 5)
    assert "stop" in env.log and env.log[-1] == (50, 0)
    assert runner.mode == STANDBY and runner.warning == LOST and runner.recorder is None


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_crash_always_stops_and_saves(runner, env, monkeypatch, error):
    start_race(runner)
    folder = runner.recorder.folder

    def crash(_):
        raise error

    monkeypatch.setattr(run_real.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(runner.detector, "detect", crash)
    env.new_frame()
    with pytest.raises(error):
        run_real.run(runner)
    assert env.log[-1] == "stop"
    assert read_race(folder)[0] == [20, 20]


# ------------------------------------------------------------- recorder
def test_triple_recording_matches(runner, env):
    start_race(runner, frames=30)
    folder, sent = runner.recorder.folder, env.log[-30:]
    runner.on_key(SPACE)
    assert sorted(p.name for p in folder.iterdir()) == ["commands.csv", "original.mp4", "overlay.mp4"]
    counts, text, rows = read_race(folder)
    assert text.splitlines()[0] == "time,frame,wheel,speed"
    assert counts == [30, 30] and len(rows) == 30
    assert [int(r["frame"]) for r in rows] == list(range(30))
    assert [float(r["time"]) for r in rows] == pytest.approx([i / FPS for i in range(30)], abs=0.001)
    for row, (wheel, speed) in zip(rows, sent):
        assert (float(row["wheel"]), float(row["speed"])) == pytest.approx((wheel, speed), abs=0.006)


def test_race_without_frames_leaves_no_broken_files(runner):
    drive(runner, 12)
    runner.on_key(SPACE)
    runner.on_key(SPACE)
    assert not list(runner.out_dir.iterdir())


# --------------------------------------------------------------- config
def test_real_config_only_changes_the_copy(base):
    sim_value = base["control"]["steering"]["outside_cm"]
    assert real_config(base)["control"]["steering"]["outside_cm"] == base["control_real"]["outside_cm"]
    assert real_config(base, swing=False)["control"]["steering"]["outside_cm"] == 0
    assert base["control"]["steering"]["outside_cm"] == sim_value
    del base["control_real"]  # the block is optional
    assert real_config(base)["control_real"]["stale_frame_stop_s"] == 0.5


def test_real_speed_and_car_model_overrides(runner, base):
    before = copy.deepcopy(base)
    base["control_real"].update(max_pct=61, min_turn_pct=47, max_speed_cm_s=111, throttle_deadband_pct=33)
    before["control_real"] = copy.deepcopy(base["control_real"])
    config = real_config(base)
    speed, car = config["control"]["speed"], config["sim"]["car"]
    assert (speed["max_pct"], speed["min_turn_pct"]) == (61, 47)
    assert (car["max_speed_cm_s"], car["throttle_deadband_pct"]) == (111, 33)
    assert base == before  # `control` and `sim` keep their own values
    # The values from params.yaml reach the running controller, and its latency compensation.
    real, used = runner.real, runner.controller
    assert used.cfg["speed"]["min_turn_pct"] == pytest.approx(real["min_turn_pct"] * runner.speed_scale)
    assert used.car["throttle_deadband_pct"] == real["throttle_deadband_pct"]
    used.history.append((0.1, 50.0, 100.0))
    assert used._motion_since_frame()[0] == pytest.approx(0.1 * real["max_speed_cm_s"])
    used.history[0] = (0.1, 50.0, real["throttle_deadband_pct"])
    assert used._motion_since_frame()[0] == 0
    for key in ("max_pct", "min_turn_pct", "max_speed_cm_s", "throttle_deadband_pct"):
        del base["control_real"][key]  # every override is optional
    config = real_config(base)
    assert config["control"]["speed"] == base["control"]["speed"] and config["sim"] == base["sim"]


def test_lost_speed_override(runner, env, base):
    before = copy.deepcopy(base["control"])
    base["control_real"]["lost_speed_pct"] = 57
    assert real_config(base)["control"]["lost"]["speed_pct"] == 57
    assert base["control"] == before  # the simulator keeps its own value
    # The value from params.yaml is what the car gets when the lane disappears.
    start_race(runner)
    env.frame = BLACK
    drive(runner, 3)
    assert env.log[-1][1] == pytest.approx(runner.real["lost_speed_pct"] * runner.speed_scale)
    del base["control_real"]["lost_speed_pct"]  # the override is optional
    assert real_config(base)["control"]["lost"] == before["lost"]


def test_speed_keys_scale_and_clamp(runner, base):
    full = base["control_real"]["max_pct"]
    start = runner.speed_scale
    runner.on_key(ord("+"))
    runner.on_key(ord("]"))
    assert runner.speed_scale == pytest.approx(start + 0.10)
    assert runner.controller.cfg["speed"]["max_pct"] == pytest.approx(full * runner.speed_scale)
    for key, limit in (("-", 0.3), ("+", 1.2)):
        for _ in range(40):
            runner.on_key(ord(key))
        assert runner.speed_scale == limit


# ------------------------------------------------------ hardware adapter
class FakeCamera:
    def __init__(self, _):
        self.stamp, self.released = 1.0, False

    def get_frame(self):
        return BLACK, self.stamp

    def release(self):
        self.released = True


class FakeSocket:
    """Collects packets instead of sending them: these tests can never move a real car."""

    def __init__(self, *_):
        self.packets = []

    def sendto(self, data, _):
        self.packets.append(data)

    def close(self):
        pass


def test_real_env_frames_watchdog_and_close(base, monkeypatch):
    monkeypatch.setattr(car_io.socket, "socket", FakeSocket)
    monkeypatch.setattr(car_io, "STOP_INTERVAL_S", 0.0)
    monkeypatch.setattr(real_env, "LatestFrameReader", FakeCamera)
    stop = base["hardware"]["throttle_stop"]
    with real_env.RealCarEnv(base, command_timeout_s=0.1) as env:
        assert isinstance(env, CarEnvironment)
        env.get_frame()
        env.get_frame()
        assert (env.frame_id, env.timestamp) == (1, 1.0)  # the same frame twice
        env.camera.stamp = 2.0
        env.get_frame()
        assert (env.frame_id, env.timestamp) == (2, 2.0)

        env.send_command(70, 40)
        assert env.driver.throttle > stop
        deadline = time.perf_counter() + 2
        while env.driver.throttle != stop and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert env.driver.throttle == stop  # no new commands: the watchdog stopped the car
        env.send_command(70, 40)
    last = env.driver._sock.packets[-car_io.STOP_PACKETS:]
    assert all(p[10] == stop for p in last) and env.camera.released
