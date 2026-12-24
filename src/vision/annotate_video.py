"""Draw the lane centerline and the required Wheel / Speed on a recorded video or photo (Step 6).

    python -m src.vision.annotate_video --input in.mp4 --output out.mp4 --profile real
    python -m src.vision.annotate_video --input assets/sample_fpv.png --output out.png --profile real
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.control.controller import Controller
from src.vision.lane_detector import LaneDetector

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "params.yaml"
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}


class Annotator:
    """The same LaneDetector and Controller as in the car, applied to recorded frames."""

    def __init__(self, config, profile):
        self.detector = LaneDetector(config, profile)
        # Nobody executes these commands: there is no own motion to compensate for, and no
        # racing line to set up. Show the steering that follows the yellow centerline.
        self.controller = Controller(config, latency_s=0.0, swing_wide=False)
        self.found, self.compute_ms = 0, []

    def process(self, frame, dt):
        if (frame.shape[1], frame.shape[0]) != self.detector.size:
            frame = cv2.resize(frame, self.detector.size, interpolation=cv2.INTER_AREA)
        started = time.perf_counter()
        lane = self.detector.detect(frame)
        wheel, speed = self.controller.update(lane, dt)
        self.compute_ms.append(1000 * (time.perf_counter() - started))
        self.found += lane.valid
        return self.detector.draw_overlay(frame, lane, wheel, speed, self.controller.target_cm)

    def report(self, output):
        n = len(self.compute_ms)
        print(f"Saved {output}: {n} frame(s), lane found in {100 * self.found / n:.1f} %, "
              f"{np.mean(self.compute_ms):.2f} ms/frame")


def annotate_image(annotator, args):
    frame = cv2.imread(args.input)
    if frame is None:
        raise SystemExit(f"Cannot read {args.input}")
    # A photo has no history: let the speed ramp settle on the same frame.
    view = annotator.process(frame, dt=annotator.controller.settle_s)
    if not cv2.imwrite(args.output, view):
        raise SystemExit(f"Cannot write {args.output}")
    if args.preview:
        cv2.imshow("Preview", view)
        cv2.waitKey(0)


def annotate_video(annotator, args, default_fps):
    source = cv2.VideoCapture(args.input)
    if not source.isOpened():
        raise SystemExit(f"Cannot read {args.input}")
    fps = source.get(cv2.CAP_PROP_FPS) or default_fps
    output = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             annotator.detector.size)
    if not output.isOpened():
        raise SystemExit(f"Cannot write {args.output}")
    while True:
        ok, frame = source.read()
        if not ok:
            break
        view = annotator.process(frame, 1 / fps)
        output.write(view)
        if args.preview:
            cv2.imshow("Preview (Q to stop)", view)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    source.release()
    output.release()
    if not annotator.compute_ms:
        raise SystemExit(f"No frames in {args.input}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help=".mp4 video, or a .png/.jpg photo")
    parser.add_argument("--output", required=True, help="same kind of file as the input")
    parser.add_argument("--profile", choices=["real", "sim"], default="real",
                        help="which perception profile in config/params.yaml to use")
    parser.add_argument("--preview", action="store_true", help="also show it in a window")
    args = parser.parse_args()
    if Path(args.input).resolve() == Path(args.output).resolve():
        raise SystemExit("--output must be a different file than --input")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    annotator = Annotator(config, args.profile)
    if Path(args.input).suffix.lower() in IMAGE_TYPES:
        annotate_image(annotator, args)
    else:
        annotate_video(annotator, args, config["sim"]["fps"])
    if args.preview:
        cv2.destroyAllWindows()
    annotator.report(args.output)


if __name__ == "__main__":
    main()
