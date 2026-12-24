"""Turn a LaneDetection into (wheel_pct, speed_pct).

    1. Latency: the frame is old, so first work out how far the car has moved since then,
       using the commands it was sent, and shift the lane by that much.
    2. Steering: PD on the sideways error of a lookahead point on the lane. Before a sharp
       turn the path moves to the outside, because the car cannot turn as tight as the lane.
    3. Speed: fast when the lane ahead is straight, slow when it bends.

Coordinates are cm on the floor: x = ahead of the rear axle, y = to the right.
"""
from collections import deque

import numpy as np


class Controller:
    def __init__(self, config, latency_s=None, swing_wide=True):
        self.cfg = config["control"]
        self.car = config["sim"]["car"]                       # measured car, used read-only
        measured_s = config["sim"]["latency_ms"] / 1000
        self.latency_s = measured_s if latency_s is None else latency_s
        self.outside_cm = self.cfg["steering"]["outside_cm"] if swing_wide else 0.0
        self.settle_s = 100 / self.cfg["speed"]["rise_pct_s"]  # time to reach any speed
        self.max_angle = np.arctan(self.car["wheelbase_cm"] / self.car["min_turn_radius_cm"])
        self.reset()

    def reset(self):
        self.history = deque()     # (dt, wheel_pct, speed_pct) sent but not visible yet
        self.old_wheel = 50.0      # wheel position at the moment the frame was taken
        self.last_error, self.slope, self.speed, self.lost_s = None, 0.0, 0.0, 0.0
        self.outside = 0.0         # current shift: -1 = fully left, +1 = fully right
        self.target_cm = None      # lookahead point in the frame's coordinates, for drawing

    def update(self, lane, dt):
        if lane.valid:
            self.lost_s = 0.0
            wheel, speed = self._follow(lane, dt)
        else:
            wheel, speed = self._search(lane, dt)
        wheel, speed = float(np.clip(wheel, 0, 100)), float(np.clip(speed, 0, 100))
        self._remember(dt, wheel, speed)
        return wheel, speed

    # ------------------------------------------------------------- driving
    def _follow(self, lane, dt):
        steer, speeds = self.cfg["steering"], self.cfg["speed"]
        dx, dy, yaw = self._motion_since_frame()
        c, s = np.cos(yaw), np.sin(yaw)
        to_now = np.array([[c, -s], [s, c]])  # for row vectors: rotates by -yaw
        points = (lane.points_cm - [dx, dy]) @ to_now
        points = self._shift_outside(points, lane.turn_rad, dt)

        # Lookahead point: first path point at least lookahead_cm away.
        distance = np.hypot(*points.T)
        far = (distance >= steer["lookahead_cm"]) & (points[:, 0] > 0)
        target = points[far.argmax()] if far.any() else points[-1]
        self.target_cm = target @ to_now.T + [dx, dy]

        # Bend (1/cm) of the arc from the rear axle to the target; 1.0 = full lock.
        error = 2 * target[1] / (target @ target) * self.car["min_turn_radius_cm"]
        if self.last_error is not None:
            keep = steer["d_smoothing"]
            self.slope = keep * self.slope + (1 - keep) * (error - self.last_error) / dt
        self.last_error = error
        wheel = 50 + 50 * (steer["kp"] * error + steer["kd"] * self.slope)

        sharpness = max(abs(lane.turn_rad) / np.radians(speeds["slow_turn_deg"]),
                        abs(error) / speeds["slow_steer"])
        goal = speeds["max_pct"] - min(1.0, sharpness) * (speeds["max_pct"] - speeds["min_turn_pct"])
        self.speed = min(goal, self.speed + speeds["rise_pct_s"] * dt)  # brake at once, speed up gently
        return wheel, self.speed

    def _shift_outside(self, points, turn_rad, dt):
        """Drive on the outside of a turn: the car cannot turn as tight as the lane center.
        The shift comes quickly when a turn appears and is released slowly behind it."""
        steer = self.cfg["steering"]
        low, full = np.radians(steer["outside_from_deg"]), np.radians(steer["outside_full_deg"])
        goal = -np.sign(turn_rad) * np.clip((abs(turn_rad) - low) / (full - low), 0, 1)
        growing = goal * self.outside >= 0 and abs(goal) > abs(self.outside)
        seconds = steer["outside_in_s"] if growing else steer["outside_out_s"]
        self.outside += (goal - self.outside) * min(1.0, dt / seconds)

        step = np.gradient(points, axis=0)
        normal = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.hypot(*step.T)[:, None]
        return points + self.outside * self.outside_cm * normal  # normal points right

    def _search(self, lane, dt):
        """Lane lost: keep turning the way the lane was going, slowly, then give up and stop."""
        lost = self.cfg["lost"]
        self.lost_s += dt
        self.last_error, self.slope, self.target_cm = None, 0.0, None
        self.speed = lost["speed_pct"] if lane.last_turn and self.lost_s < lost["stop_after_s"] else 0.0
        return 50 + 50 * lost["steer"] * lane.last_turn, self.speed

    # ------------------------------------------------------------- latency
    def _remember(self, dt, wheel, speed):
        self.history.append((dt, wheel, speed))
        while self.history and sum(h[0] for h in self.history) - self.history[0][0] >= self.latency_s - dt / 2:
            old_dt, old_wheel, _ = self.history.popleft()
            self.old_wheel = self._turn_wheel(self.old_wheel, old_wheel, old_dt)

    def _turn_wheel(self, wheel, command, dt):
        limit = self.car["steering_rate_pct_s"] * dt
        return wheel + float(np.clip(command - wheel, -limit, limit))

    def _motion_since_frame(self):
        """(dx, dy, yaw) driven since the frame was taken, from the commands already sent."""
        x = y = yaw = 0.0
        wheel, dead = self.old_wheel, self.car["throttle_deadband_pct"]
        for dt, command, speed_pct in self.history:
            wheel = self._turn_wheel(wheel, command, dt)
            speed = max(0.0, (speed_pct - dead) / (100 - dead)) * self.car["max_speed_cm_s"]
            bend = np.tan((wheel - 50) / 50 * self.max_angle) / self.car["wheelbase_cm"]
            yaw += speed * dt * bend
            x, y = x + speed * dt * np.cos(yaw), y + speed * dt * np.sin(yaw)
        return x, y, yaw
