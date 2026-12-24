"""Record one race: original.mp4, overlay.mp4 and commands.csv, one entry per camera frame.

A background thread does the writing, so a slow disk never delays the steering. The three
files always match, because a frame, its overlay and its CSV row travel together.
"""
import csv
import queue
import threading
import time
from pathlib import Path

import cv2

HEADER = ["time", "frame", "wheel", "speed"]


class RaceRecorder:
    def __init__(self, out_dir, fps, size, queue_frames):
        name = time.strftime("race_%Y%m%d_%H%M%S")
        self.folder, copies = Path(out_dir) / name, 1
        while self.folder.exists():  # never overwrite an older race
            copies += 1
            self.folder = Path(out_dir) / f"{name}_{copies}"
        self.folder.mkdir(parents=True)
        self.fps, self.size = round(fps, 2), tuple(size)
        self.frames, self.dropped, self.last_time = 0, 0, 0.0
        self.error = None
        self._videos = [self._open_video("original.mp4"), self._open_video("overlay.mp4")]
        self._csv = open(self.folder / "commands.csv", "w", newline="", encoding="utf-8")
        self._rows = csv.writer(self._csv, lineterminator="\n")
        self._rows.writerow(HEADER)
        self._queue = queue.Queue(maxsize=queue_frames)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open_video(self, name):
        path = str(self.folder / name)
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        video = cv2.VideoWriter(path, cv2.CAP_FFMPEG, codec, self.fps, self.size)
        if not video.isOpened():  # this OpenCV has no FFmpeg: let it choose
            video = cv2.VideoWriter(path, codec, self.fps, self.size)
        if not video.isOpened():
            raise OSError(f"Cannot write {path}")
        return video

    def add(self, seconds, original, overlay, wheel_pct, speed_pct):
        """Never waits. The images must not be changed afterwards."""
        try:
            self._queue.put_nowait((seconds, original, overlay, wheel_pct, speed_pct))
        except queue.Full:
            self.dropped += 1  # missing from all three files, so they still match

    def _run(self):
        try:
            for seconds, original, overlay, wheel, speed in iter(self._queue.get, None):
                if self.error:
                    continue  # keep emptying the queue, so close() cannot hang
                try:
                    self._videos[0].write(original)
                    self._videos[1].write(overlay)
                    self._rows.writerow([f"{seconds:.3f}", self.frames, f"{wheel:.2f}", f"{speed:.2f}"])
                    self.frames, self.last_time = self.frames + 1, seconds
                except Exception as error:  # e.g. disk full: reported by close()
                    self.error = error
        finally:
            for video in self._videos:
                video.release()
            self._csv.close()

    def close(self):
        """Write what is still waiting, finalize the files and print a summary."""
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()
        if self.error:
            print(f"WARNING: recording failed after {self.frames} frames: {self.error}")
        if self.frames == 0:  # a video without frames cannot be opened by any player
            for name in ("original.mp4", "overlay.mp4", "commands.csv"):
                (self.folder / name).unlink(missing_ok=True)
            self.folder.rmdir()
            print("Race ended before the first frame: nothing saved")
            return
        measured = (self.frames - 1) / self.last_time if self.last_time > 0 else 0.0
        print(f"Race saved: {self.last_time:.1f} s, {self.frames} frames, "
              f"measured {measured:.1f} FPS (video file: {self.fps:.1f} FPS)\n  {self.folder}")
        if self.dropped:
            print(f"WARNING: disk too slow, {self.dropped} frames are missing from all three files")
