"""Autonomous driving in the simulator (Step 5).

    python -m src.sim.run_auto                            live window: Q quit, R reset
    python -m src.sim.run_auto --record demo.mp4          same, and save the video
    python -m src.sim.run_auto --headless --seconds 60    benchmark: prints laps and timing
"""
import argparse
import time

import cv2
import numpy as np

from src.control.controller import Controller
from src.control.interfaces import CarEnvironment
from src.sim.fpv_sim import FPVSim, draw_minimap
from src.sim.track_map import load_config
from src.vision.lane_detector import LaneDetector

TITLE = "Autonomous FPV Simulator"


class SimEnvironment(CarEnvironment):
    """Makes the simulator look like a car: every command moves it one camera frame ahead."""

    def __init__(self, config):
        self.sim = FPVSim(config)
        self.reset()

    def reset(self):
        self.frame = self.sim.reset()

    def get_frame(self):
        return self.frame

    def send_command(self, wheel_pct, speed_pct):
        self.frame, _ = self.sim.step(wheel_pct, speed_pct)

    def stop(self):
        self.send_command(50, 0)


class RaceStats:
    """Counts laps and lane departures. A lap is clean if no body corner ever left the lane."""

    def __init__(self):
        self.lap_times, self.clean_laps, self.events = [], 0, 0
        self.lap_start_s, self.lap_is_clean, self.was_in_lane = 0.0, True, True
        self.compute_ms = []

    def update(self, sim, compute_s):
        self.compute_ms.append(1000 * compute_s)
        self.events += self.was_in_lane and not sim.in_lane
        self.was_in_lane = sim.in_lane
        self.lap_is_clean &= sim.in_lane
        if sim.lap_count > len(self.lap_times):
            now = sim.steps * sim.dt
            self.lap_times.append(now - self.lap_start_s)
            self.clean_laps += self.lap_is_clean
            self.lap_start_s, self.lap_is_clean = now, True

    def report(self, sim):
        seconds, steps = sim.steps * sim.dt, max(1, sim.steps)
        lap = f"{np.mean(self.lap_times):.2f} s" if self.lap_times else "no finished lap"
        print(f"Simulated time:         {seconds:.1f} s  (latency {sim.cfg['latency_ms']} ms)")
        print(f"Clean laps:             {self.clean_laps}  (finished laps: {len(self.lap_times)})")
        print(f"Average lap time:       {lap}")
        print("Lap times:              " + ", ".join(f"{t:.2f}" for t in self.lap_times))
        print(f"Off-track events:       {self.events}")
        print(f"Off-track time:         {100 * sim.out_of_lane_frames / steps:.2f} %")
        print(f"Vision+control latency: {np.mean(self.compute_ms):.2f} ms/frame average, "
              f"{np.max(self.compute_ms):.2f} ms worst")


def open_video(path, fps, frame):
    height, width = frame.shape[:2]
    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not video.isOpened():
        raise SystemExit(f"Cannot write {path}")
    return video


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    parser.add_argument("--seconds", type=float, help="simulated race time (headless default: 60)")
    parser.add_argument("--record", metavar="OUT.mp4", help="save the annotated video")
    args = parser.parse_args()
    if args.headless and args.seconds is None:
        args.seconds = 60.0

    config = load_config()
    env = SimEnvironment(config)
    sim = env.sim
    detector, controller, stats = LaneDetector(config, "sim"), Controller(config), RaceStats()
    video = None
    try:
        while args.seconds is None or sim.steps < round(args.seconds / sim.dt):
            started = time.perf_counter()
            frame = env.get_frame()
            lane = detector.detect(frame)
            wheel, speed = controller.update(lane, sim.dt)
            compute_s = time.perf_counter() - started
            env.send_command(wheel, speed)
            stats.update(sim, compute_s)

            if args.headless and not args.record:
                continue
            view = detector.draw_overlay(frame, lane, wheel, speed, controller.target_cm)
            view = np.hstack([view, draw_minimap(sim, view.shape[0])])
            if args.record:
                video = video or open_video(args.record, sim.cfg["fps"], view)
                video.write(view)
            if args.headless:
                continue
            cv2.imshow(TITLE, view)
            spare_ms = int((sim.dt - (time.perf_counter() - started)) * 1000)
            key = cv2.waitKey(max(1, spare_ms)) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r"):
                env.reset()
                detector.reset()
                controller.reset()
                stats = RaceStats()
        stats.report(sim)
    finally:
        env.stop()
        if video:
            video.release()
            print(f"Saved {args.record}")
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
