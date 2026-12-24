"""The real car behind the same CarEnvironment interface as the simulator.

    with RealCarEnv(config, command_timeout_s=0.5) as env:
        frame = env.get_frame()          # then compare env.frame_id / env.timestamp
        env.send_command(wheel_pct=50, speed_pct=20)

Leaving the `with` block always stops the car.
"""
import threading
import time

from src.control.interfaces import CarEnvironment
from src.hardware.car_io import LatestFrameReader, UDPCarDriver


class RealCarEnv(CarEnvironment):
    def __init__(self, config, command_timeout_s):
        self.timeout_s = command_timeout_s
        self.frame_id = 0       # goes up by one for every fresh frame handed out
        self.timestamp = 0.0    # time.perf_counter() when that frame arrived
        self._last_command = time.perf_counter()
        self._closing = threading.Event()
        self.camera = LatestFrameReader(config)
        try:
            self.driver = UDPCarDriver(config)
        except BaseException:
            self.camera.release()
            raise
        self._watchdog = threading.Thread(target=self._watch, daemon=True)
        self._watchdog.start()

    def get_frame(self):
        """Newest frame. frame_id and timestamp stay the same while no new one arrives."""
        frame, timestamp = self.camera.get_frame()
        if timestamp != self.timestamp:
            self.frame_id += 1
            self.timestamp = timestamp
        return frame

    def send_command(self, wheel_pct, speed_pct):
        self._last_command = time.perf_counter()
        self.driver.send_command(wheel_pct, speed_pct)

    def stop(self):
        """Fail-safe stop: repeated stop-and-center packets, takes about 0.5 s."""
        self.driver.stop_and_center()

    def _watch(self):
        """The driver repeats the last command forever. If the program hangs (dragging the
        window on Windows is enough), nobody would stop the car, so this thread does."""
        while not self._closing.wait(self.timeout_s / 10):
            moving = self.driver.throttle != self.driver.hw["throttle_stop"]
            if moving and time.perf_counter() - self._last_command > self.timeout_s:
                self.driver.send_command(50, 0)

    def close(self):
        self._closing.set()
        try:
            self.driver.close()  # stops the car first
        finally:
            self.camera.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
