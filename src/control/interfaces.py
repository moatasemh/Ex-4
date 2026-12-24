"""The one contract between the control loop and whatever it drives (simulator or real car)."""
from abc import ABC, abstractmethod

import numpy as np


class CarEnvironment(ABC):
    @abstractmethod
    def get_frame(self) -> np.ndarray:
        """Newest 640x360 BGR camera frame. Copy it before drawing on it."""

    @abstractmethod
    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        """wheel: 0 = full left, 50 = straight, 100 = full right. speed: 0 = stop, 100 = max."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the car and center the wheels."""
