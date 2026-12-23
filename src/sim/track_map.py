"""Turn the photo of the pink mat into a clean top-down map + drivable-lane mask.

Check it visually:  python -m src.sim.track_map   -> assets/sim_lane_mask_check.png
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "config" / "params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class TrackMap:
    image: np.ndarray          # clean top-down BGR image
    drivable_mask: np.ndarray  # 255 = strictly between the two solid lines
    px_per_cm: float
    start_line: np.ndarray     # [left end, right end] in map pixels
    checkpoints: list          # same format as start_line, in driving order
    start_pose: tuple          # (x, y, yaw): map pixels, radians, yaw grows clockwise


def line_forward(line):
    """Unit driving direction across a [left end, right end] line (image y points down)."""
    dx, dy = line[1] - line[0]
    return np.array([dy, -dx]) / np.hypot(dx, dy)


def build_drivable_mask(image, mat_gray, threshold):
    """The mat is pink everywhere, so use the shape of the two solid lines, not color."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = (gray < threshold * mat_gray).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # The two solid loops have by far the largest bounding boxes; dashes and text are small.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    box_area = stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT]
    box_area[0] = 0  # label 0 is the background
    inner_id, outer_id = np.argsort(box_area)[-2:]

    # Lane = area enclosed by the outer loop, minus the inner loop and everything in it.
    contours, tree = cv2.findContours((labels == outer_id).astype(np.uint8),
                                      cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = [c for c, node in zip(contours, tree[0]) if node[3] >= 0]
    if not holes:
        raise RuntimeError("Outer line is not closed: check outer_line_patch / line_threshold")
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [max(holes, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    mask[labels == outer_id] = 0  # hole contours run along the line itself
    inner, _ = cv2.findContours((labels == inner_id).astype(np.uint8),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask, inner, -1, 0, cv2.FILLED)
    return mask


def build_track(sim_cfg):
    cfg = sim_cfg["track"]
    photo = cv2.imread(str(ROOT / cfg["image"]))
    if photo is None:
        raise FileNotFoundError(cfg["image"])

    # 1. Straighten the board into a top-down rectangle.
    w, h = [int(cm * cfg["px_per_cm"]) for cm in cfg["mat_size_cm"]]
    to_map = cv2.getPerspectiveTransform(np.float32(cfg["corners"]),
                                         np.float32([[0, 0], [w, 0], [w, h], [0, h]]))

    def map_points(points):
        return cv2.perspectiveTransform(np.float32([points]), to_map)[0]

    outside = cv2.warpPerspective(np.zeros(photo.shape[:2], np.uint8), to_map, (w, h),
                                  borderValue=255) > 0
    flat = cv2.warpPerspective(photo, to_map, (w, h))
    flat[outside] = np.median(flat[~outside], axis=0)

    # 2. Divide by the local mat color: removes shadows, keeps the lines.
    k = cfg["shadow_kernel_px"]
    local_mat = cv2.blur(cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), (k, k))
    mat_color = np.array(sim_cfg["colors_bgr"]["mat"], np.float32)
    image = np.clip(flat / np.maximum(local_mat, 1.0) * mat_color, 0, 255).astype(np.uint8)
    image[cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = mat_color

    # 3. Redraw the piece of outer line that the photo cut off.
    patch = np.int32(map_points(cfg["outer_line_patch"]))
    cv2.polylines(image, [patch], False, (20, 10, 20), cfg["line_width_px"], cv2.LINE_AA)

    mat_gray = cv2.cvtColor(np.uint8([[mat_color]]), cv2.COLOR_BGR2GRAY)[0, 0]
    mask = build_drivable_mask(image, float(mat_gray), cfg["line_threshold"])

    start_line = map_points(cfg["start_line"])
    x, y = start_line.mean(axis=0)
    fx, fy = line_forward(start_line)
    return TrackMap(image, mask, cfg["px_per_cm"], start_line,
                    [map_points(c) for c in cfg["checkpoints"]],
                    (float(x), float(y), float(np.arctan2(fy, fx))))


def draw_check(track):
    """Green = drivable, yellow = start line + start direction, blue = checkpoints."""
    out = track.image.copy()
    lane = track.drivable_mask > 0
    out[lane] = (0.5 * out[lane] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    for line in track.checkpoints:
        cv2.line(out, *[tuple(map(int, p)) for p in line], (255, 0, 0), 4)
    cv2.line(out, *[tuple(map(int, p)) for p in track.start_line], (0, 255, 255), 6)
    x, y, yaw = track.start_pose
    tip = (int(x + 100 * np.cos(yaw)), int(y + 100 * np.sin(yaw)))
    cv2.arrowedLine(out, (int(x), int(y)), tip, (0, 255, 255), 6, tipLength=0.3)
    return out


if __name__ == "__main__":
    track = build_track(load_config()["sim"])
    path = ROOT / "assets" / "sim_lane_mask_check.png"
    cv2.imwrite(str(path), draw_check(track))
    print(f"Saved {path}")
    print(f"Start pose (x, y, yaw): {track.start_pose}")
