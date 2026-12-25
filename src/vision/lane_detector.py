"""Find the lane centerline in one FPV frame, and draw the result.

The whole mat is pink, so color alone cannot show the lane. The black ink can:
    solid line -- half a lane -- dashed center -- half a lane -- solid line
How it works:
    1. Unroll the floor into a small top-down picture (1 pixel = a fixed number of mm).
    2. Ink = dark pixels surrounded by pink mat, cleaned with morphology. Long pieces are the
       solid lines, short pieces are dashes.
    3. Score every floor position: good on a dash or half a lane away from the nearest solid
       line, bad on a solid line or off the mat. One visible line is enough for this.
    4. Grow paths away from the car, one scan row at a time, and keep the best-scoring one.
       Rows turn with the lane, which is what makes 180 degree turns work.

All distances are cm on the floor: x = ahead of the rear axle, y = to the right.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

YELLOW, RED, GREEN = (0, 255, 255), (0, 0, 255), (0, 200, 0)
WHITE, GREY, DARK = (255, 255, 255), (110, 110, 110), (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX
MIN_MAT_AHEAD = 0.95  # real profile: less mat than this right in front = the car may be off the mat


@dataclass
class LaneDetection:
    valid: bool = False
    confidence: float = 0.0        # 0..1, how well the ink fits a lane
    offset_cm: float = 0.0         # lane center at the nearest scan row, + = to the right
    heading_rad: float = 0.0       # lane direction there, + = lane points right
    turn_rad: float = 0.0          # how much the visible lane bends ahead, + = right turn
    last_turn: int = 0             # -1 left, +1 right: direction to search if the lane is lost
    points_cm: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # near to far


class LaneDetector:
    def __init__(self, config, profile="sim"):
        self.cfg = config["perception"]
        if profile not in self.cfg["profiles"]:
            raise ValueError(f"Unknown profile '{profile}': use {list(self.cfg['profiles'])}")
        self.profile = self.cfg["profiles"][profile]
        self.is_real = profile == "real"
        camera = config["sim"]["camera"]
        self.size = tuple(camera["size"])
        self._build_floor_view(camera)
        self._build_scan()
        self.reset()

    def reset(self):
        self.last = LaneDetection()  # last VALID lane
        self.last_turn = 0
        self.flip_count = 0          # real profile: bends in a row against last_turn

    # ------------------------------------------------------------- geometry
    def _build_floor_view(self, camera):
        """Homographies between the image, the floor in cm, and the top-down picture."""
        (w, h), floor = self.size, self.cfg["floor"]
        focal = w / 2 / np.tan(np.radians(camera["hfov_deg"]) / 2)
        height, horizon = self.profile["camera_height_cm"], self.profile["horizon_row"]
        ahead = np.array([1.0, 0.0, -camera["forward_cm"]])  # distance from the lens
        self.floor_to_image = np.array([focal * np.array([0, 1.0, 0]) + w / 2 * ahead,
                                        [0, 0, focal * height] + horizon * ahead,
                                        ahead])
        self.scale = floor["px_per_cm"]
        self.lens_x, self.x_near = camera["forward_cm"], floor["near_cm"]
        self.y_left = -floor["half_width_cm"]
        cols = int(2 * floor["half_width_cm"] * self.scale)
        rows = int((floor["far_cm"] - self.x_near) * self.scale)
        top_to_floor = np.array([[0, 1 / self.scale, self.x_near],
                                 [1 / self.scale, 0, self.y_left], [0, 0, 1.0]])
        self.top_to_image = self.floor_to_image @ top_to_floor
        self.top_size = (cols, rows)
        seen = self._unroll(np.full((h, w), 255, np.uint8), cv2.INTER_NEAREST)
        self.seen = seen > 0
        inner = cv2.erode(seen, np.ones((5, 5), np.uint8), borderValue=0)
        self.view_edge = self.seen & (inner == 0)
        # The nearest visible floor straight ahead: one scan step deep, half a lane wide.
        row, col = np.indices(self.seen.shape)
        first_row = np.flatnonzero(self.seen.any(axis=1))[0]
        near = row < first_row + self.cfg["scan"]["step_cm"] * self.scale
        side_cm = np.abs((col + 0.5) / self.scale + self.y_left)
        self.front = self.seen & near & (side_cm < self.cfg["lane_half_width_cm"] / 2)

    def _unroll(self, image, interpolation=cv2.INTER_LINEAR):
        return cv2.warpPerspective(image, self.top_to_image, self.top_size,
                                   flags=interpolation | cv2.WARP_INVERSE_MAP)

    def to_image(self, points_cm):
        """Floor cm -> image pixels, for drawing."""
        points = np.float64(points_cm).reshape(1, -1, 2)
        return cv2.perspectiveTransform(points, self.floor_to_image)[0]

    # ------------------------------------------------------------------ ink
    def find_ink(self, frame):
        """Top-down masks (solid lines, dashes, mat), each 0 or 255."""
        cfg, hsv_cfg = self.cfg["ink"], self.profile["hsv"]
        hsv = cv2.cvtColor(self._unroll(frame), cv2.COLOR_BGR2HSV)
        pink = cv2.inRange(hsv, np.array(hsv_cfg["mat_low"]), np.array(hsv_cfg["mat_high"]))
        if cv2.countNonZero(pink) < cfg["min_mat_px"]:
            return [np.zeros(pink.shape, np.uint8)] * 3
        # Closing erases everything as thin as a drawn line. What it leaves is the local mat
        # brightness, so shadows and glare spots are not mistaken for ink. Unseen floor counts
        # as plain mat, or lines touching the edge of the view would be lost.
        value = hsv[:, :, 2].copy()
        value[~self.seen] = self._mat_brightness(value, pink)[~self.seen]
        without_lines = self._close(value, cfg["max_line_px"])
        dark = np.uint8(value < self.profile["ink_max_brightness"] * without_lines) * 255
        pink = cv2.subtract(pink, dark)
        pink[~self.seen] = 255
        mat = self._biggest_piece(self._close(pink, cfg["max_line_px"]))
        ink = cv2.bitwise_and(dark, mat)
        ink[~self.seen] = 0
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((cfg["join_px"],) * 2, np.uint8))

        # Long pieces are solid lines, short ones are dashes, tiny ones are dirt.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        length = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) / self.scale
        length[0] = 0  # label 0 is the background
        solid = np.uint8(length > self.profile["max_dash_cm"]) * 255
        dash = np.uint8((length > cfg["min_dash_cm"]) & (solid == 0)) * 255
        solid, dash = solid[labels], dash[labels]
        return solid, self._join_dashes(solid, dash, mat), mat

    def _mat_brightness(self, value, pink):
        """Brightness to assume for unseen floor. In the real profile it is taken from the mat
        nearby: with the overall average, a shadow at the edge of the view would look like ink."""
        average = cv2.mean(value, pink)[0]
        size = self.profile["edge_brightness_px"]
        if size == 0:
            return np.full(value.shape, average, np.float32)
        weight = np.float32(pink > 0)
        near = cv2.blur(weight, (size, size))
        total = cv2.blur(value * weight, (size, size))
        return np.where(near > 0.01, total / np.maximum(near, 0.01), average)

    def _biggest_piece(self, mat):
        """The mat is one piece: drop pink-looking floor, feet and furniture."""
        visible = cv2.bitwise_and(mat, np.uint8(self.seen) * 255)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(visible)
        if len(stats) > 2:
            biggest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            mat[(visible > 0) & (labels != biggest)] = 0
        return mat

    def _join_dashes(self, solid, dash, mat):
        """Stretch every dash along its own direction, so the gaps still show the centerline.
        Ink that comes close to a solid line or to the edge of the mat is a broken piece of a
        solid line, not a dash: dropped."""
        reach = self.profile["dash_extend_cm"] * self.scale
        if reach == 0:
            return dash
        walls = (solid > 0) | ((mat == 0) & self.seen)
        wall_free = cv2.distanceTransform(np.uint8(~walls), cv2.DIST_L2, 5) if walls.any() else None
        joined = np.zeros_like(dash)
        for contour in cv2.findContours(dash, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            points = contour[:, 0]
            if wall_free is not None:
                gap = wall_free[points[:, 1], points[:, 0]].min() / self.scale
                if gap < self.profile["dash_wall_gap_cm"]:
                    continue
            vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            along = (points - [x0, y0]) @ [vx, vy]
            ends = [(int(round(x0 + t * vx)), int(round(y0 + t * vy)))
                    for t in (along.min() - reach, along.max() + reach)]
            cv2.drawContours(joined, [contour], -1, 255, cv2.FILLED)
            cv2.line(joined, *ends, 255, 2)
        return joined

    @staticmethod
    def _close(image, size):
        """Morphological closing that also works at the edges of the picture."""
        framed = cv2.copyMakeBorder(image, *[size] * 4, cv2.BORDER_REPLICATE)
        closed = cv2.morphologyEx(framed, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        return closed[size:-size, size:-size]

    def score_map(self, frame):
        """How much each floor position looks like the lane center (about -2 .. +2), and where
        that is known: inside the camera view, or close enough to a line that is in view."""
        cfg, half = self.cfg["score"], self.cfg["lane_half_width_cm"]
        solid, dash, mat = self.find_ink(frame)
        self.mat_ahead = np.count_nonzero(mat[self.front]) / np.count_nonzero(self.front)
        if not solid.any() and not dash.any():
            return np.zeros(solid.shape, np.float32), self.seen
        score, known = np.zeros(solid.shape, np.float32), self.seen
        if solid.any():
            to_line, nearest = cv2.distanceTransformWithLabels(
                255 - solid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            to_line /= self.scale
            score = 1 - np.abs(to_line - half) / cfg["tolerance_cm"]
            too_far = to_line > half  # the other line may simply be out of view
            score[too_far] = np.maximum(score[too_far], -cfg["open_mat_cost"])
            # A line cut off by the edge of the view goes on, we just cannot see where. So
            # hidden places are only known if their nearest ink is not at such a cut.
            is_cut = np.zeros(nearest.max() + 1, bool)
            is_cut[nearest[(solid > 0) & self.view_edge]] = True
            known = self.seen | ((to_line < half + cfg["tolerance_cm"]) & ~is_cut[nearest])
        glow = cv2.GaussianBlur(np.float32(dash) / 255, (0, 0), cfg["dash_blur_cm"] * self.scale)
        score += self.profile["dash_bonus"] * np.minimum(1.0, glow * cfg["dash_gain"])
        score[(mat == 0) & self.seen] = -cfg["off_mat_cost"]
        return np.maximum(score, -cfg["max_cost"]).astype(np.float32), known

    # ----------------------------------------------------------------- scan
    def _build_scan(self):
        scan = self.cfg["scan"]

        def spread(limit, step):
            return np.arange(-limit, limit + step / 2, step)

        self.turn_step = np.radians(scan["turn_step_deg"])
        self.turns = np.radians(spread(scan["max_turn_deg"], scan["turn_step_deg"]))
        y, angle = np.meshgrid(spread(scan["start_offset_cm"], scan["start_offset_step_cm"]),
                               np.radians(spread(scan["start_angle_deg"], scan["start_angle_step_deg"])))
        self.start_y, self.start_angle = y.ravel(), angle.ravel()

    def _look_up(self, score, known, x, y):
        """Score at floor positions, and whether it is known there."""
        rows, cols = score.shape
        r = np.int32(np.floor((x - self.x_near) * self.scale))
        c = np.int32(np.floor((y - self.y_left) * self.scale))
        inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        r, c = np.where(inside, r, 0), np.where(inside, c, 0)
        sure = known[r, c] & inside
        return np.where(sure, score[r, c], 0.0), sure

    def _follow(self, score, known):
        """Grow many paths row by row, keeping the best ones.
        Returns the winner as rows of (x, y, score, known)."""
        scan = self.cfg["scan"]
        # First guesses: short straight pieces in many places and directions. All of them are
        # scored before any is dropped, so a wrong lane in the last frame cannot stick.
        n = scan["start_rows"]
        ahead = np.arange(n) * scan["step_cm"]
        angle, turn = self.start_angle, np.zeros(len(self.start_y))
        xs = scan["start_cm"] + np.cos(angle)[:, None] * ahead
        ys = self.start_y[:, None] + np.sin(angle)[:, None] * ahead
        gain, sure = self._look_up(score, known, xs, ys)
        # The lane cannot jump between two frames. At the start, assume it is in the middle.
        total = (gain.sum(axis=1) - scan["jump_cost"] * np.abs(self.start_y - self.last.offset_cm)
                 - scan["swing_cost"] * np.abs(angle - self.last.heading_rad))
        entered, finished = sure.any(axis=1), np.zeros(len(xs), bool)
        paths = np.stack([xs, ys, gain, sure], axis=2)  # (path, row, values)
        keep = np.argsort(-total)[:scan["paths_kept"]]
        x, y, angle, turn, total = xs[keep, -1], ys[keep, -1], angle[keep], turn[keep], total[keep]
        entered, finished, paths = entered[keep], finished[keep], paths[keep]

        for _ in range(scan["rows"] - n):
            # Try every turn from every path.
            parent = np.repeat(np.arange(len(x)), len(self.turns))
            new_turn = np.tile(self.turns, len(x))
            middle = angle[parent] + new_turn / 2
            new_x = x[parent] + np.cos(middle) * scan["step_cm"]
            new_y = y[parent] + np.sin(middle) * scan["step_cm"]
            new_angle = angle[parent] + new_turn
            gain, sure = self._look_up(score, known, new_x, new_y)
            # A path that has left the known area is finished: it may not come back elsewhere.
            done = finished[parent] | (entered[parent] & ~sure)
            gain, sure = np.where(done, 0.0, gain), sure & ~done
            new_total = (total[parent] + gain - scan["turn_cost"] * new_turn ** 2
                         - scan["turn_change_cost"] * (new_turn - turn[parent]) ** 2)
            # Best first, and only one path per (place, direction), so different ideas survive.
            order = np.argsort(-new_total)
            place = np.round(np.stack([new_x, new_y, new_angle / self.turn_step], axis=1)[order])
            _, first = np.unique(place @ [1e6, 1e3, 1.0], return_index=True)
            keep = order[np.sort(first)[:scan["paths_kept"]]]
            x, y, angle, turn, total = (new_x[keep], new_y[keep], new_angle[keep],
                                        new_turn[keep], new_total[keep])
            entered, finished = entered[parent[keep]] | sure[keep], done[keep]
            row = np.stack([x, y, gain[keep], sure[keep]], axis=1)[:, None]
            paths = np.concatenate([paths[parent[keep]], row], axis=1)
        return paths[int(total.argmax())]

    def _refine(self, points, score, known):
        """The search moves in coarse steps. Slide every point sideways to the best spot nearby
        and smooth the path, so that the steering does not jitter."""
        scan = self.cfg["scan"]
        step = np.gradient(points, axis=0)
        normal = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.hypot(*step.T)[:, None]
        slide = np.linspace(-scan["refine_cm"], scan["refine_cm"], scan["refine_steps"])
        spots = points[:, None] + slide[:, None] * normal[:, None]
        value, _ = self._look_up(score, known, spots[..., 0], spots[..., 1])
        weight = np.exp(scan["refine_sharpness"] * value)
        points = points + (weight @ slide / weight.sum(axis=1))[:, None] * normal
        for _ in range(scan["smooth_passes"]):
            points[1:-1] = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
        return points

    def _end_of_dashes(self, row_scores):
        """Number of rows to trust: once on the dashes, do not run on far beyond the last one.
        Further away the path could slip around the end of a solid line into the next lane."""
        rows = np.flatnonzero(row_scores > 1.0)  # only a dash can lift a score above 1
        if len(rows) == 0:
            return len(row_scores)  # no dashes in view: the solid lines have to do
        allowed = self.profile["max_rows_past_dash"]
        gaps = np.flatnonzero(np.diff(rows) > allowed + 1)
        last = rows[gaps[0]] if len(gaps) else rows[-1]
        return int(last) + 1 + allowed

    def detect(self, frame):
        scan = self.cfg["scan"]
        flips_before, self.flip_count = self.flip_count, 0  # any other frame breaks the row
        score, floor_known = self.score_map(frame)
        path = self._follow(score, floor_known)
        points, known = path[:, :2], path[:, 3] > 0

        # Keep the path up to the last row that really looked like a lane center.
        good = known & (path[:, 2] > scan["good_score"])
        keep = np.flatnonzero(good)[-1] + 1 if good.any() else 0
        keep = min(keep, self._end_of_dashes(path[:, 2]))
        confidence = float(path[:keep, 2].clip(0, 1).sum() / known[:keep].sum()) if keep else 0.0
        if keep < scan["min_rows"] or good.sum() < scan["min_good_rows"] or confidence < scan["min_confidence"]:
            # Lane lost: report it honestly, but remember which way the lane was turning.
            return LaneDetection(confidence=confidence, last_turn=self.last_turn)

        points = self._refine(points[:keep], score, floor_known)
        # Real camera: a path with no row in view is only a guess next to a line at the edge.
        # Fine while the car is on the mat, but off the mat it would hide that the lane is lost.
        guess = self.is_real and not self._look_up(score, self.seen, *points.T)[1].any()
        if guess and self.mat_ahead < MIN_MAT_AHEAD:
            return LaneDetection(confidence=confidence, last_turn=self.last_turn)
        step = np.diff(points, axis=0)
        angles = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
        turn = float(angles[-1] - angles[0])
        if abs(turn) > np.radians(scan["min_turn_deg"]) and not guess:
            self._remember_turn(int(np.sign(turn)), float(angles[0]), flips_before)
        self.last = LaneDetection(True, confidence, float(points[0, 1]), float(angles[0]),
                                  turn, self.last_turn, points)
        return self.last

    def _remember_turn(self, side, heading, flips_before):
        """Update last_turn. Real camera: noise must not send the search for a lost lane the
        wrong way, so a switch needs several frames, and a lane that itself still points far
        to the old side does not count."""
        if self.is_real and self.last_turn == -side:
            if -side * heading > np.radians(self.profile["flip_max_away_deg"]):
                return
            self.flip_count = flips_before + 1
            if self.flip_count < self.profile["flip_frames"]:
                return
            self.flip_count = 0
        self.last_turn = side

    # -------------------------------------------------------------- overlay
    def draw_overlay(self, frame, detection, wheel_pct, speed_pct, target_cm=None):
        """Copy of the frame with the yellow centerline, target point and required controls."""
        out = frame.copy()
        if detection.valid:
            line = np.int32(np.round(np.clip(self.to_image(detection.points_cm), -5000, 5000)))
            cv2.polylines(out, [line], False, DARK, 8, cv2.LINE_AA)
            cv2.polylines(out, [line], False, YELLOW, 4, cv2.LINE_AA)
            # Points closer than the lens cannot be projected into the image.
            if target_cm is not None and target_cm[0] > self.lens_x + 1:
                spot = tuple(int(v) for v in self.to_image(target_cm)[0])
                cv2.circle(out, spot, 10, RED, cv2.FILLED, cv2.LINE_AA)
                cv2.circle(out, spot, 10, WHITE, 2, cv2.LINE_AA)
        self._draw_hud(out, detection, wheel_pct, speed_pct)
        return out

    @staticmethod
    def _draw_hud(out, detection, wheel_pct, speed_pct):
        panel = out[8:112, 8:330]
        panel[:] = cv2.addWeighted(panel, 0.35, np.full_like(panel, DARK), 0.65, 0)
        x0, x1 = 170, 316  # both bars share the same left and right end

        def text(message, y, color=WHITE):
            cv2.putText(out, message, (18, y), FONT, 0.6, color, 2, cv2.LINE_AA)

        # Steering gauge: fills from the middle towards the side the wheels must turn.
        text(f"Wheel: {wheel_pct:.0f}%", 34)
        middle, tip = (x0 + x1) // 2, int(x0 + (x1 - x0) * wheel_pct / 100)
        cv2.rectangle(out, (x0, 22), (x1, 36), GREY, cv2.FILLED)
        cv2.rectangle(out, (min(middle, tip), 22), (max(middle, tip), 36), YELLOW, cv2.FILLED)
        cv2.line(out, (middle, 18), (middle, 40), WHITE, 2)
        for label, x in (("L", x0 - 14), ("R", x1 + 3)):
            cv2.putText(out, label, (x, 34), FONT, 0.4, WHITE, 1, cv2.LINE_AA)

        # Speed bar: starts at 0, forward only.
        text(f"Speed: {speed_pct:.0f}%", 66)
        cv2.rectangle(out, (x0, 54), (x1, 68), GREY, cv2.FILLED)
        cv2.rectangle(out, (x0, 54), (int(x0 + (x1 - x0) * speed_pct / 100), 68), GREEN, cv2.FILLED)

        if detection.valid:
            text(f"LANE OK  {100 * detection.confidence:.0f}%", 98, GREEN)
        else:
            side = {-1: "search left", 0: "stop", 1: "search right"}[detection.last_turn]
            text(f"LANE LOST  {side}", 98, RED)
