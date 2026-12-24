"""Tune parameters from config/params.yaml against the benchmark, one small step at a time.

    python -m src.eval.train --target sim_control --trials 8
    python -m src.eval.train --target real_vision --trials 8 --save-best reports/best_params.yaml

Coordinate search: move one parameter up, if that does not help move it down, keep it only if
the score improves, go on with the next one. No randomness: same config, same result.
real_vision is tuned on the train video only; a result that is worse on the validation video
is thrown away. config/params.yaml changes only with --apply.
"""
import argparse
import copy
from pathlib import Path

import yaml

from src.eval.benchmark import benchmark_sim, run_video
from src.sim.track_map import ROOT, load_config

PARAMS_PATH = ROOT / "config" / "params.yaml"
MIN_SCALE = 0.1  # stop when the steps are ten times smaller than at the start


def get_value(config, path):
    for key in path.split("."):
        config = config[key]
    return config


def with_values(config, changes):
    """Copy of the config with {"a.b.c": value} replaced."""
    config = copy.deepcopy(config)
    for path, value in changes.items():
        *parents, name = path.split(".")
        get_value(config, ".".join(parents))[name] = value
    return config


def edit_yaml(text, changes):
    """Replace single numbers in the YAML text, so that all comments survive."""
    lines, parents, done = text.splitlines(keepends=True), [], set()
    for i, line in enumerate(lines):
        name, colon, rest = line.partition(":")
        if not colon or not name.strip() or name.strip()[0] in "#-":
            continue
        indent = len(name) - len(name.lstrip())
        parents = [p for p in parents if p[0] < indent] + [(indent, name.strip())]
        path = ".".join(p[1] for p in parents)
        if path in changes:
            old = rest.split()[0]
            lines[i] = name + colon + rest.replace(old, repr(changes[path]), 1)
            done.add(path)
    result = "".join(lines)
    if done != set(changes) or yaml.safe_load(result) != with_values(yaml.safe_load(text), changes):
        raise RuntimeError("Could not edit the YAML text safely, nothing was written")
    return result


def search(config, space, evaluate, trials, min_gain, shrink):
    """Returns ({path: new value}, report before, report after). evaluate() returns a dict with
    a "score". `trials` is the number of candidates tried after the starting point."""
    before = best = evaluate(config)
    changes, used, scale = {}, 0, 1.0
    print(f"start      score {best['score']:8.3f}")
    while scale >= MIN_SCALE:
        improved = False
        for path, (step, low, high) in space.items():
            for direction in (1, -1):
                current = get_value(with_values(config, changes), path)
                value = round(float(min(high, max(low, current + direction * step * scale))), 4)
                if value == current:
                    continue
                if used == trials:
                    return changes, before, best
                used += 1
                report = evaluate(with_values(config, {**changes, path: value}))
                better = report["score"] > best["score"] + min_gain
                print(f"trial {used:3}  score {report['score']:8.3f}  {'KEEP' if better else 'no  '}"
                      f"  {path}: {current} -> {value}", flush=True)
                if better:
                    changes[path], best, improved = value, report, True
                    break
        if not improved:
            scale *= shrink
    return changes, before, best


def evaluate_sim(config):
    report = benchmark_sim(config)
    return {**report, "score": report["sim_score"]}


def evaluate_video(config, split):
    report = run_video(config, config["eval"]["real"][f"{split}_video"])
    return {**report, "score": report["real_score"]}


def print_before_after(title, before, after, keys):
    print(f"\n{title:28}{'before':>10}{'after':>10}")
    for key in ("score", *keys):
        values = ["-" if r[key] is None else f"{r[key]:.3f}" for r in (before, after)]
        print(f"{key:28}{values[0]:>10}{values[1]:>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=["sim_control", "real_vision"], required=True)
    parser.add_argument("--trials", type=int, default=8, help="number of candidates to try")
    parser.add_argument("--save-best", metavar="FILE.yaml", help="write a full tuned copy of params.yaml")
    parser.add_argument("--apply", action="store_true", help="write the result to config/params.yaml")
    args = parser.parse_args()
    if args.save_best and Path(args.save_best).resolve() == PARAMS_PATH.resolve():
        raise SystemExit("--save-best must be another file. Use --apply to change config/params.yaml")

    config = load_config()
    cfg = config["eval"]["train"]
    is_sim = args.target == "sim_control"
    evaluate = evaluate_sim if is_sim else lambda c: evaluate_video(c, "train")
    print(f"Tuning {args.target}: {args.trials} trials")
    changes, before, after = search(config, cfg[args.target], evaluate, args.trials,
                                    cfg["min_gain"], cfg["shrink"])

    if is_sim:
        print_before_after("Simulator", before, after,
                           ["laps_60s", "clean_laps", "avg_lap_s", "off_track_events",
                            "off_track_pct", "steering_jitter"])
    else:
        keys = ["detection_rate_pct", "centerline_jump_rate_pct", "steering_jitter"]
        print_before_after("Train video", before, after, keys)
        if changes:
            old = evaluate_video(config, "validation")
            new = evaluate_video(with_values(config, changes), "validation")
            print_before_after("Validation video", old, new, keys)
            if new["score"] < old["score"]:
                print("REJECTED: worse on the validation video, so this is overfitting.")
                changes = {}

    print("\nChanges: " + (", ".join(f"{k} = {v}" for k, v in changes.items()) or "none, keep the current config"))
    with open(PARAMS_PATH, encoding="utf-8", newline="") as f:  # newline="": keep line endings
        text = edit_yaml(f.read(), changes)
    if args.save_best:
        out = Path(args.save_best)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(text.encode("utf-8"))
        print(f"Saved {out}")
    if args.apply and changes:
        PARAMS_PATH.write_bytes(text.encode("utf-8"))
        print("Updated config/params.yaml")
    else:
        print("config/params.yaml was not changed")


if __name__ == "__main__":
    main()
