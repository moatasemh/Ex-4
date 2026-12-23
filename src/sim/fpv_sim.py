"""Lightweight FPV simulator of the RC car on our mat.

    sim = FPVSim();  frame = sim.reset();  frame, info = sim.step(wheel_pct, speed_pct)

Drive it by hand:  python -m src.sim.fpv_sim
"""
import time
from collections import deque

import cv2
import numpy as np

from src.sim.track_map import build_track, line_forward, load_config

KEYS_HELP = "W/S speed | A/D steer | C center | SPACE stop | R reset | Q quit"


class FPVSim:
    def __init__(self, config=None):
        self.cfg = (config or load_config())["sim"]
        self.track = build_track(self.cfg)
        self.dt = 1.0 / self.cfg["fps"]
        self.delay_steps = round(self.cfg["latency_ms"] / 1000 / self.dt)
        # Gates to cross in order; the last one is the start/finish line.
        self.gates = self.track.checkpoints + [self.track.start_line]
        self.rng = np.random.default_rng(self.cfg["perturb"]["seed"])
        self.reset()

    # ---------------------------------------------------------------- API
    def reset(self):
        self.x, self.y, self.yaw = self.track.start_pose  # rear-axle center, map pixels
        self.wheel = 50.0   # actual wheel position, lags behind the command
        self.speed = 0.0    # cm/s
        self.steps = self.lap_count = self.out_of_lane_frames = self.next_gate = 0
        self.in_lane = self._check_lane()
        # The camera shows where the car was `latency_ms` ago (one delay covers video + command).
        self.pose_queue = deque([self.track.start_pose] * (self.delay_steps + 1),
                                maxlen=self.delay_steps + 1)
        self._pick_perturbation()
        return self._render(self.pose_queue[0])

    def step(self, wheel_pct, speed_pct):
        old = np.array([self.x, self.y])
        self._move(float(np.clip(wheel_pct, 0, 100)), float(np.clip(speed_pct, 0, 100)))
        self._update_laps(old, np.array([self.x, self.y]))
        self.in_lane = self._check_lane()
        self.out_of_lane_frames += not self.in_lane
        self.steps += 1
        self.pose_queue.append((self.x, self.y, self.yaw))
        return self._render(self.pose_queue[0]), self._info()

    def _info(self):
        """True state of the car right now (not delayed)."""
        return {"in_lane": self.in_lane, "lap_count": self.lap_count,
                "elapsed_s": self.steps * self.dt,
                "out_of_lane_frames": self.out_of_lane_frames}

    # ------------------------------------------------------------ physics
    def _move(self, wheel_cmd, speed_cmd):
        """Kinematic bicycle model."""
        car = self.cfg["car"]
        target = np.clip(wheel_cmd + car["steering_trim_pct"], 0, 100)
        max_change = car["steering_rate_pct_s"] * self.dt
        self.wheel += np.clip(target - self.wheel, -max_change, max_change)

        dead = car["throttle_deadband_pct"]
        self.speed = max(0.0, (speed_cmd - dead) / (100 - dead)) * car["max_speed_cm_s"]

        max_angle = np.arctan(car["wheelbase_cm"] / car["min_turn_radius_cm"])
        angle = (self.wheel - 50) / 50 * max_angle
        distance = self.speed * self.dt
        self.yaw += distance * np.tan(angle) / car["wheelbase_cm"]
        self.x += distance * np.cos(self.yaw) * self.track.px_per_cm
        self.y += distance * np.sin(self.yaw) * self.track.px_per_cm

    def car_corners(self):
        """Body corners in map pixels: rear-left, front-left, front-right, rear-right."""
        car, scale = self.cfg["car"], self.track.px_per_cm
        mid, half_l, half_w = car["wheelbase_cm"] / 2, car["length_cm"] / 2, car["width_cm"] / 2
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[self.x + (f * c - r * s) * scale, self.y + (f * s + r * c) * scale]
                         for f, r in [(mid - half_l, -half_w), (mid + half_l, -half_w),
                                      (mid + half_l, half_w), (mid - half_l, half_w)]])

    def _check_lane(self):
        mask = self.track.drivable_mask
        h, w = mask.shape
        return all(0 <= x < w and 0 <= y < h and mask[int(y), int(x)] > 0
                   for x, y in self.car_corners())

    def _update_laps(self, old, new):
        left, right = self.gates[self.next_gate]
        forward, across = line_forward(self.gates[self.next_gate]), right - left
        crossed = (old - left) @ forward < 0 <= (new - left) @ forward
        if crossed and 0 <= (new - left) @ across <= across @ across:
            self.next_gate = (self.next_gate + 1) % len(self.gates)
            self.lap_count += self.next_gate == 0

    # ------------------------------------------------------------- camera
    def _render(self, pose):
        cam, colors = self.cfg["camera"], self.cfg["colors_bgr"]
        (w, h), scale = cam["size"], self.track.px_per_cm
        focal = w / 2 / np.tan(np.radians(cam["hfov_deg"]) / 2)
        cp, sp = np.cos(np.radians(cam["pitch_deg"])), np.sin(np.radians(cam["pitch_deg"]))
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        cam_x, cam_y = x + cam["forward_cm"] * scale * c, y + cam["forward_cm"] * scale * s
        height = cam["height_cm"] * scale

        # Map pixel (X, Y, 1) -> distance ahead / to the right of the lens -> image pixel.
        ahead = np.array([c, s, -(c * cam_x + s * cam_y)])
        right = np.array([-s, c, s * cam_x - c * cam_y])
        one = np.array([0, 0, 1.0])
        depth = ahead * cp + one * height * sp
        down = one * height * cp - ahead * sp
        to_image = np.array([focal * right + w / 2 * depth, focal * down + h / 2 * depth, depth])

        frame = cv2.warpPerspective(self.track.image, to_image, (w, h), flags=cv2.INTER_LINEAR,
                                    borderValue=colors["floor"])
        horizon = int(np.clip(np.ceil(h / 2 - focal * sp / cp) + 1, 0, h))
        frame[:horizon] = colors["background"]
        return self._perturb(frame)

    def _pick_perturbation(self):
        p, (w, h) = self.cfg["perturb"], self.cfg["camera"]["size"]
        self.gain = self.rng.uniform(*p["brightness"])
        spot = np.zeros((h, w, 3), np.uint8)
        center = (int(self.rng.uniform(0, w)), int(self.rng.uniform(h / 2, h)))
        cv2.circle(spot, center, p["glare_radius_px"], (p["glare_strength"],) * 3, cv2.FILLED)
        self.glare = cv2.GaussianBlur(spot, (0, 0), p["glare_radius_px"] / 2)

    def _perturb(self, frame):
        if not self.cfg["perturb"]["enabled"]:
            return frame
        blur = self.cfg["perturb"]["blur_px"]
        frame = cv2.convertScaleAbs(frame, alpha=self.gain)
        return cv2.GaussianBlur(cv2.add(frame, self.glare), (blur, blur), 0)


# ------------------------------------------------------------ manual driving
def draw_minimap(sim, height):
    """Top-down view of the TRUE car position. Green = in lane, red = out."""
    scale = height / sim.track.image.shape[0]
    view = cv2.resize(sim.track.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    color = (0, 255, 0) if sim.in_lane else (0, 0, 255)
    cv2.line(view, *[tuple(map(int, p * scale)) for p in sim.track.start_line], (0, 255, 255), 2)
    corners = sim.car_corners() * scale
    cv2.fillPoly(view, [np.int32(corners)], color)
    center = corners.mean(axis=0)
    tip = center + 25 * np.array([np.cos(sim.yaw), np.sin(sim.yaw)])
    cv2.arrowedLine(view, tuple(map(int, center)), tuple(map(int, tip)), color, 2, tipLength=0.4)
    return view


def main():
    sim = FPVSim()
    keys = sim.cfg["manual"]
    wheel, speed = 50, 0
    title = "FPV Simulator - CLICK HERE"
    print(KEYS_HELP)
    while True:
        started = time.perf_counter()
        frame, info = sim.step(wheel, speed)

        view = frame.copy()
        color = (0, 160, 0) if info["in_lane"] else (0, 0, 255)
        lines = [(f"Wheel: {wheel}%  Speed: {speed}%", (40, 40, 40)),
                 (f"Lap: {info['lap_count']}  Time: {info['elapsed_s']:.1f}s", (40, 40, 40)),
                 (f"{'IN LANE' if info['in_lane'] else 'OUT OF LANE'}"
                  f"  (out frames: {info['out_of_lane_frames']})", color),
                 (KEYS_HELP, (40, 40, 40))]
        for i, (text, text_color) in enumerate(lines):
            cv2.putText(view, text, (12, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2)
        cv2.imshow(title, np.hstack([view, draw_minimap(sim, view.shape[0])]))

        # Wait for the rest of the frame time so the sim runs at real speed.
        spare_ms = int((sim.dt - (time.perf_counter() - started)) * 1000)
        key = cv2.waitKey(max(1, spare_ms)) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord("w"):
            speed = min(100, speed + keys["speed_step_pct"])
        elif key == ord("s"):
            speed = max(0, speed - keys["speed_step_pct"])
        elif key == ord("a"):
            wheel = max(0, wheel - keys["wheel_step_pct"])
        elif key == ord("d"):
            wheel = min(100, wheel + keys["wheel_step_pct"])
        elif key == ord("c"):
            wheel = 50
        elif key == ord(" "):
            speed = 0
        elif key == ord("r"):
            sim.reset()
            wheel, speed = 50, 0
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
