"""One benchmark for the simulator (closed loop) and the recorded real videos (open loop).

    python -m src.eval.benchmark --mode all --out reports/benchmark.json

Scores depend only on the driving and the detections, never on how fast this computer is, so
the same config always gets the same score. Compute time is reported and checked separately.
All weights and limits are in config/params.yaml under "eval".
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.control.controller import Controller
from src.sim.run_auto import RaceStats, SimEnvironment
from src.sim.track_map import ROOT, load_config
from src.vision.lane_detector import LaneDetector


def jitter(wheels):
    """Average change of the wheel command between two frames, in wheel%."""
    return float(np.abs(np.diff(wheels)).mean()) if len(wheels) > 1 else 0.0


def timing(compute_ms):
    return {"avg_frame_ms": float(np.mean(compute_ms)),
            "p95_frame_ms": float(np.percentile(compute_ms, 95))}


# ------------------------------------------------------------- simulator
def move_start(sim, lateral_cm, heading_deg):
    """Start the car beside the lane center and/or turned. + = to the right."""
    x, y, yaw = sim.track.start_pose
    side = lateral_cm * sim.track.px_per_cm
    sim.track.start_pose = (x - side * np.sin(yaw), y + side * np.cos(yaw),
                            yaw + np.radians(heading_deg))


def sim_run_score(run, weights):
    pace = 60 / run["avg_lap_s"] if run["avg_lap_s"] else 0.0  # laps per minute
    return (100 * pace / weights["target_laps_min"]
            - weights["off_track_cost"] * run["off_track_pct"]
            - weights["event_cost"] * run["off_track_events"] * 60 / run["seconds"]
            - weights["jitter_cost"] * run["steering_jitter"])


def run_sim(config, seconds, lateral_cm=0.0, heading_deg=0.0):
    """Drive the simulator for `seconds` of simulated time."""
    env = SimEnvironment(config)
    sim = env.sim
    move_start(sim, lateral_cm, heading_deg)
    env.reset()
    detector, controller, stats = LaneDetector(config, "sim"), Controller(config), RaceStats()
    wheels = []
    for _ in range(round(seconds / sim.dt)):
        started = time.perf_counter()
        wheel, speed = controller.update(detector.detect(env.get_frame()), sim.dt)
        compute_s = time.perf_counter() - started
        env.send_command(wheel, speed)
        stats.update(sim, compute_s)
        wheels.append(wheel)
    run = {"seconds": seconds, "laps": len(stats.lap_times), "clean_laps": int(stats.clean_laps),
           "avg_lap_s": float(np.mean(stats.lap_times)) if stats.lap_times else None,
           "off_track_events": int(stats.events),
           "off_track_pct": 100 * sim.out_of_lane_frames / sim.steps,
           **timing(stats.compute_ms), "steering_jitter": jitter(wheels)}
    run["score"] = sim_run_score(run, config["eval"]["sim"]["score"])
    return run


def benchmark_sim(config):
    """The nominal run gives the headline numbers, the perturbed runs only add to the score."""
    cfg = config["eval"]["sim"]
    nominal = run_sim(config, cfg["nominal_s"])
    perturbed = [{**start, **run_sim(config, cfg["perturbed_s"], **start)}
                 for start in cfg["perturbed_starts"]]
    weight = cfg["score"]["nominal_weight"]
    score = weight * nominal["score"] + (1 - weight) * np.mean([r["score"] for r in perturbed])
    return {"latency_ms": config["sim"]["latency_ms"],
            "laps_60s": nominal["laps"] * 60 / cfg["nominal_s"],
            **{key: value for key, value in nominal.items() if key not in ("laps", "score")},
            "nominal_score": nominal["score"], "perturbed": perturbed, "sim_score": float(score)}


# ----------------------------------------------------------- real videos
def real_run_score(run, weights):
    return (run["detection_rate_pct"] - weights["jump_cost"] * run["centerline_jump_rate_pct"]
            - weights["jitter_cost"] * run["steering_jitter"])


def is_jump(old, new, cfg):
    return (abs(new.offset_cm - old.offset_cm) > cfg["jump_cm"]
            or abs(np.degrees(new.heading_rad - old.heading_rad)) > cfg["jump_deg"])


def run_video(config, path):
    """Detector + controller on a recording, set up as in src/vision/annotate_video.py."""
    cfg = config["eval"]["real"]
    source = cv2.VideoCapture(str(ROOT / path))
    if not source.isOpened():
        raise SystemExit(f"Cannot read {path} (recordings/ is not in git: copy the videos there)")
    dt = 1 / (source.get(cv2.CAP_PROP_FPS) or config["sim"]["fps"])
    detector = LaneDetector(config, "real")
    controller = Controller(config, latency_s=0.0, swing_wide=False)  # nobody drives
    compute_ms, wheels, found, pairs, jumps, last = [], [], 0, 0, 0, None
    while True:
        ok, frame = source.read()
        if not ok:
            break
        if (frame.shape[1], frame.shape[0]) != detector.size:
            frame = cv2.resize(frame, detector.size, interpolation=cv2.INTER_AREA)
        started = time.perf_counter()
        lane = detector.detect(frame)
        wheel, _ = controller.update(lane, dt)
        compute_ms.append(1000 * (time.perf_counter() - started))
        wheels.append(wheel)
        found += lane.valid
        if lane.valid and last is not None:
            pairs += 1
            jumps += bool(is_jump(last, lane, cfg))
        last = lane if lane.valid else None
    source.release()
    if not compute_ms:
        raise SystemExit(f"No frames in {path}")
    run = {"video": path, "frames": len(compute_ms),
           "detection_rate_pct": 100 * found / len(compute_ms), **timing(compute_ms),
           "steering_jitter": jitter(wheels),
           "centerline_jump_rate_pct": 100 * jumps / max(1, pairs)}
    run["real_score"] = real_run_score(run, cfg["score"])
    return run


def benchmark_real(config):
    cfg = config["eval"]["real"]
    return {"train": run_video(config, cfg["train_video"]),
            "validation": run_video(config, cfg["validation_video"])}


# ---------------------------------------------------------------- report
def check_limits(report, limits):
    """{check: passed} for everything that was measured."""
    checks = {}
    if "sim" in report:
        sim = report["sim"]
        checks["sim laps in 60 s"] = sim["laps_60s"] >= limits["min_laps_60s"]
        checks["sim off-track time"] = sim["off_track_pct"] <= limits["max_off_track_pct"]
        checks["sim frame time"] = sim["avg_frame_ms"] < limits["max_avg_frame_ms"]
    for split, run in report.get("real", {}).items():
        checks[f"{split} detection rate"] = run["detection_rate_pct"] >= limits["min_detection_rate_pct"]
        checks[f"{split} frame time"] = run["avg_frame_ms"] < limits["max_avg_frame_ms"]
    return checks


def print_table(title, columns, rows):
    """columns: {heading: run}, rows: {label: (key, format)}"""
    print(f"\n{title}\n{'':26}" + "".join(f"{name:>18}" for name in columns))
    for label, (key, form) in rows.items():
        values = [run.get(key) for run in columns.values()]
        print(f"{label:26}" + "".join(f"{'-' if v is None else format(v, form):>18}" for v in values))


def print_report(report):
    speed = {"Frame time avg (ms)": ("avg_frame_ms", ".2f"), "Frame time p95 (ms)": ("p95_frame_ms", ".2f")}
    if "sim" in report:
        sim = report["sim"]
        columns = {"nominal": {**sim, "laps": sim["laps_60s"], "score": sim["nominal_score"]}}
        for run in sim["perturbed"]:
            columns[f"{run['lateral_cm']:+g}cm {run['heading_deg']:+g}deg"] = run
        print_table(f"SIMULATOR, closed loop, latency {sim['latency_ms']} ms", columns, {
            "Run length (s)": ("seconds", ".0f"), "Laps": ("laps", ".0f"),
            "Clean laps": ("clean_laps", ".0f"), "Average lap (s)": ("avg_lap_s", ".2f"),
            "Off-track events": ("off_track_events", ".0f"), "Off-track time (%)": ("off_track_pct", ".2f"),
            **speed, "Steering jitter (%/frame)": ("steering_jitter", ".2f"), "Run score": ("score", ".2f")})
        print(f"sim_score = {sim['sim_score']:.2f}")
    if "real" in report:
        print_table("REAL VIDEOS, open loop, profile real", report["real"], {
            "Frames": ("frames", ".0f"), "Lane found (%)": ("detection_rate_pct", ".2f"), **speed,
            "Steering jitter (%/frame)": ("steering_jitter", ".2f"),
            "Centerline jumps (%)": ("centerline_jump_rate_pct", ".2f"), "real_score": ("real_score", ".2f")})
    print("\nLIMITS")
    for name, passed in report["checks"].items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["sim", "real", "all"], default="all")
    parser.add_argument("--out", metavar="FILE.json", help="also save the results")
    args = parser.parse_args()

    config, report = load_config(), {}
    if args.mode in ("sim", "all"):
        report["sim"] = benchmark_sim(config)
    if args.mode in ("real", "all"):
        report["real"] = benchmark_real(config)
    report["checks"] = check_limits(report, config["eval"]["limits"])
    print_report(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {out}")
    if not all(report["checks"].values()):
        raise SystemExit("Benchmark is outside the limits")


if __name__ == "__main__":
    main()
