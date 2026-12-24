"""Fast checks of the whole framework (< 10 s, no car, no network, no recordings needed).

    pip install pytest
    pytest -v
"""
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so that plain `pytest` finds the src folder

from src.control.controller import Controller
from src.control.interfaces import CarEnvironment
from src.eval import benchmark, train
from src.hardware import car_io
from src.sim.run_auto import SimEnvironment
from src.vision.lane_detector import LaneDetection, LaneDetector

STOP, DT = 0x80, 1 / 30


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load((ROOT / "config" / "params.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sample_frame(config):
    frame = cv2.imread(str(ROOT / "assets" / "sample_fpv.png"))
    return cv2.resize(frame, tuple(config["sim"]["camera"]["size"]))


# ------------------------------------------------------------- UDP driver
class FakeSocket:
    """Collects packets instead of sending them: these tests can never move a real car."""

    def __init__(self, *_):
        self.packets, self.closed = [], False

    def sendto(self, data, address):
        self.packets.append(data)

    def close(self):
        self.closed = True


@pytest.fixture
def driver(config, monkeypatch):
    monkeypatch.setattr(car_io.socket, "socket", FakeSocket)
    monkeypatch.setattr(car_io, "STOP_INTERVAL_S", 0.0)
    car = car_io.UDPCarDriver(config)
    yield car
    if not car._sock.closed:
        car.close()


def assert_stopped(packets, car):
    last = packets[-car_io.STOP_PACKETS:]
    assert len(last) == car_io.STOP_PACKETS  # SRS FR-8.1: at least 10 stop packets
    assert all((p[9], p[10]) == (car.straight, STOP) for p in last)


def test_packet_layout_and_checksum():
    packet = car_io.build_packet(0x55, 0x90)
    assert packet == bytes.fromhex("ca 47 d5 00 00 00 00 00 66 55 90 80 00 00 45 99")


def test_commands_map_to_calibrated_bytes(driver):
    hw = driver.hw
    assert driver.wheel_to_byte(0) == hw["steering_min"]
    assert driver.wheel_to_byte(50) == hw["steering_center"] + hw["steering_trim_byte"]
    assert driver.wheel_to_byte(100) == hw["steering_max"]
    assert driver.speed_to_byte(0) == STOP
    assert driver.speed_to_byte(0.01) == hw["throttle_deadband_byte"]
    assert driver.speed_to_byte(100) == hw["throttle_max_byte"]


def test_driver_clamps_and_never_reverses(driver):
    for wheel in (-1e6, -1, 0, 37.5, 50, 100, 101, 1e6):
        for speed in (-1e6, -1, 0, 0.01, 50, 100, 101, 1e6):
            driver.send_command(wheel, speed)
    driver.send_command(50, -100)
    assert driver.throttle == STOP  # a negative speed is a stop, not reverse
    hw = driver.hw
    assert len(driver._sock.packets) > 20
    for p in driver._sock.packets:
        assert len(p) == 16 and p[14] == p[9] ^ p[10] ^ p[11]
        assert hw["steering_min"] <= p[9] <= hw["steering_max"]
        assert STOP <= p[10] <= hw["throttle_max_byte"]  # below 0x80 would be reverse


def test_raw_bytes_are_clamped(driver):
    driver.send_raw(-5, 999)
    assert (driver.steering, driver.throttle) == (0, 255)


def test_driver_stops_car_on_crash(driver):
    with pytest.raises(KeyboardInterrupt):
        with driver:
            driver.send_command(80, 60)
            raise KeyboardInterrupt
    assert driver._sock.closed
    assert_stopped(driver._sock.packets, driver)


def test_driver_survives_network_loss(driver, monkeypatch):
    def fail(*_):
        raise OSError("WiFi is gone")

    monkeypatch.setattr(driver._sock, "sendto", fail)
    driver.send_command(60, 30)
    assert not driver._network_ok and driver._thread.is_alive()
    monkeypatch.undo()


# --------------------------------------------------------------- detector
def assert_lane_is_usable(lane):
    assert lane.valid and 0 <= lane.confidence <= 1
    assert lane.points_cm.ndim == 2 and lane.points_cm.shape[1] == 2 and len(lane.points_cm) >= 3
    assert np.isfinite(lane.points_cm).all()
    assert np.isfinite([lane.offset_cm, lane.heading_rad, lane.turn_rad]).all()
    assert lane.last_turn in (-1, 0, 1)
    assert lane.offset_cm == lane.points_cm[0, 1]  # + = lane center is to the right


def test_detector_on_real_photo(config, sample_frame):
    detector = LaneDetector(config, "real")
    lane = detector.detect(sample_frame)
    assert_lane_is_usable(lane)
    before = sample_frame.copy()
    view = detector.draw_overlay(sample_frame, lane, 50, 0)
    assert view.shape == sample_frame.shape and (view != sample_frame).any()
    assert (sample_frame == before).all()  # the overlay is drawn on a copy


@pytest.mark.parametrize("shift_cm", [-2.0, 0.0, 2.0])
def test_detector_measures_known_offset(config, shift_cm):
    """The simulator knows the truth: a car moved right must see the lane center on its left."""
    env = SimEnvironment(config)
    benchmark.move_start(env.sim, shift_cm, 0)
    env.reset()
    lane = LaneDetector(config, "sim").detect(env.get_frame())
    assert_lane_is_usable(lane)
    # Same point of the lane for every shift; the start line is not exactly in the middle.
    assert np.interp(12, *lane.points_cm.T) == pytest.approx(-shift_cm, abs=1.0)


@pytest.mark.parametrize("car_deg", [-20, 20])
def test_detector_signs_when_car_is_turned(config, car_deg):
    """Car turned right: the lane must appear on the left and point left (both negative)."""
    env = SimEnvironment(config)
    benchmark.move_start(env.sim, 0, car_deg)
    env.reset()
    lane = LaneDetector(config, "sim").detect(env.get_frame())
    assert_lane_is_usable(lane)
    assert lane.offset_cm * car_deg < 0 and lane.heading_rad * car_deg < 0


@pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255), (170, 85, 190)])
def test_detector_reports_no_lane_on_plain_image(config, color):
    """Black, white, and bare pink mat without any line."""
    for profile in ("sim", "real"):
        frame = np.full((360, 640, 3), color, np.uint8)
        assert not LaneDetector(config, profile).detect(frame).valid


def test_vision_and_control_are_fast_enough(config, sample_frame):
    detector, controller, ms = LaneDetector(config, "real"), Controller(config), []
    for _ in range(40):
        started = time.perf_counter()
        controller.update(detector.detect(sample_frame), DT)
        ms.append(1000 * (time.perf_counter() - started))
    assert np.median(ms) < config["eval"]["limits"]["max_avg_frame_ms"]  # median: ignores hiccups


# ------------------------------------------------------------- controller
def straight_lane(offset_cm=0.0, turn_rad=0.0):
    x = np.arange(6.0, 36.0, 2.0)
    return LaneDetection(True, 1.0, offset_cm, 0.0, turn_rad, 0, np.stack([x, 0 * x + offset_cm], axis=1))


def random_lanes(count=300):
    rng = np.random.default_rng(0)
    for _ in range(count):
        lane = straight_lane(rng.uniform(-15, 15), rng.uniform(-4, 4))
        lane.valid, lane.last_turn = bool(rng.random() > 0.2), int(rng.integers(-1, 2))
        yield lane


def test_controller_output_is_bounded_and_deterministic(config):
    runs = []
    for _ in range(2):
        controller = Controller(config)
        runs.append([controller.update(lane, DT) for lane in random_lanes()])
    assert runs[0] == runs[1]
    commands = np.array(runs[0])
    assert np.isfinite(commands).all()
    assert commands.min() >= 0 and commands.max() <= 100  # speed >= 0: no reverse


def test_controller_steers_towards_the_lane(config):
    wheel = {}
    for offset in (-3.0, 0.0, 3.0):
        controller = Controller(config, latency_s=0.0, swing_wide=False)
        wheel[offset] = controller.update(straight_lane(offset), DT)[0]
    assert wheel[-3.0] < 50 < wheel[3.0] and wheel[0.0] == pytest.approx(50)


def test_controller_stops_when_lane_stays_lost(config):
    controller = Controller(config)
    for _ in range(30):
        controller.update(straight_lane(), DT)
    lost = LaneDetection(last_turn=1)
    wheel, speed = controller.update(lost, DT)
    assert wheel > 50 and 0 < speed <= config["control"]["lost"]["speed_pct"]  # searches slowly
    for _ in range(int(config["control"]["lost"]["stop_after_s"] / DT) + 2):
        _, speed = controller.update(lost, DT)
    assert speed == 0
    # Without a known direction there is nothing to search for: stop at once.
    assert Controller(config).update(LaneDetection(), DT)[1] == 0


# ------------------------------------------------- environment, benchmark
def test_car_environment_contract(config):
    with pytest.raises(TypeError):
        CarEnvironment()
    env = SimEnvironment(config)
    assert isinstance(env, CarEnvironment)
    frame = env.get_frame()
    assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8
    y = env.sim.y
    env.send_command(50, -100)
    assert env.sim.speed == 0 and env.sim.y == y  # no reverse here either
    env.send_command(50, 50)
    assert env.sim.speed > 0
    env.stop()
    assert env.sim.speed == 0


def test_sim_closed_loop_smoke(config):
    """Four seconds through the first turn, without touching a line."""
    run = benchmark.run_sim(config, seconds=4)
    assert run["off_track_events"] == 0 and run["off_track_pct"] == 0
    again = benchmark.run_sim(config, seconds=4)
    assert run["score"] == again["score"]  # the score does not depend on compute time


def test_scores_prefer_better_driving(config):
    weights = config["eval"]["sim"]["score"]
    good = {"seconds": 60, "avg_lap_s": 14.0, "off_track_pct": 0, "off_track_events": 0, "steering_jitter": 3}
    score = benchmark.sim_run_score(good, weights)
    for worse in ({"avg_lap_s": 15.0}, {"avg_lap_s": None}, {"off_track_pct": 1},
                  {"off_track_events": 1}, {"steering_jitter": 4}):
        assert benchmark.sim_run_score({**good, **worse}, weights) < score


# --------------------------------------------------------------- training
def test_search_finds_better_value_within_trials(config):
    calls = []

    def evaluate(cfg):  # best at kp = 3
        calls.append(cfg["control"]["steering"]["kp"])
        return {"score": -abs(calls[-1] - 3.0)}

    before = copy.deepcopy(config)
    changes, first, best = train.search(config, {"control.steering.kp": [0.25, 1.0, 4.0]}, evaluate,
                                        trials=5, min_gain=0.01, shrink=0.5)
    assert len(calls) == 1 + 5 and best["score"] > first["score"]
    assert config == before  # the search works on copies


def test_training_cannot_touch_measured_values(config):
    for target, prefix in (("sim_control", "control."), ("real_vision", "perception.profiles.real.")):
        for path, (_, low, high) in config["eval"]["train"][target].items():
            assert path.startswith(prefix) and low <= train.get_value(config, path) <= high


def test_yaml_edit_keeps_comments_and_other_values():
    text = (ROOT / "config" / "params.yaml").read_text(encoding="utf-8")
    edited = train.edit_yaml(text, {"control.steering.kp": 9.5})
    changed = [(a, b) for a, b in zip(text.splitlines(), edited.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0][1] == changed[0][0].replace(changed[0][0].split()[1], "9.5")
    with pytest.raises(RuntimeError):
        train.edit_yaml(text, {"control.steering.no_such_key": 1.0})
