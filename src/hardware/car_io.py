"""Hardware layer for the real car: newest camera frame in, drive commands out.

    with LatestFrameReader() as camera, UDPCarDriver() as car:
        frame, timestamp = camera.get_frame()
        car.send_command(wheel_pct=50, speed_pct=20)

Leaving the `with` block (normal exit, error or Ctrl+C) always stops the car.
"""
import socket
import threading
import time
from collections import deque
from pathlib import Path

import av
import cv2
import yaml
from av.codec.context import Flags

ROOT = Path(__file__).resolve().parents[2]

# --- Fixed protocol facts (same as beginner_car_control.py), not tunable numbers ---
BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_OFFSET = 9
THROTTLE_OFFSET = 10
CHECKSUM_OFFSET = 14            # = byte 9 ^ byte 10 ^ byte 11

# --- Fail-safe stop required by docs/SRS.md FR-8.1: 10 packets over 0.5 s ---
STOP_PACKETS = 10
STOP_INTERVAL_S = 0.05

RECONNECT_WAIT_S = 0.5          # pause before reopening a lost video stream
OPEN_TIMEOUT_S = 5.0            # give up on a transport that does not answer
READ_TIMEOUT_S = 1.0            # no video data for this long = stream lost
FPS_WINDOW = 60                 # number of recent frames used to measure the real FPS

# FFmpeg options that switch off every buffer on the way in.
LOW_LATENCY = {"fflags": "nobuffer", "flags": "low_delay", "max_delay": "0",
               "reorder_queue_size": "0", "probesize": "32768", "analyzeduration": "0"}


def load_config():
    with open(ROOT / "config" / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clamp(value, low, high):
    return max(low, min(high, value))


def build_packet(steering, throttle):
    """16-byte drive packet with a fresh XOR checksum."""
    packet = bytearray(BASE_PACKET)
    packet[STEERING_OFFSET] = steering
    packet[THROTTLE_OFFSET] = throttle
    packet[CHECKSUM_OFFSET] = packet[9] ^ packet[10] ^ packet[11]
    return bytes(packet)


class LatestFrameReader:
    """Reads the RTSP stream in the background and keeps only the newest frame.

    Frames that nobody reads pile up and become extra delay, so the thread here only
    decodes. The slower BGR conversion and resize happen in get_frame(), when needed.
    """

    def __init__(self, config=None):
        cfg = config or load_config()
        self.url = cfg["hardware"]["rtsp_url"]
        self.size = tuple(cfg["sim"]["camera"]["size"])
        self._raw, self._timestamp = None, 0.0  # newest decoded av.VideoFrame
        self._converted = (None, 0.0)           # last (BGR image, timestamp) handed out
        self._arrivals = deque(maxlen=FPS_WINDOW)
        self._lock = threading.Lock()
        self._stop = threading.Event()

        if not self._open():
            raise ConnectionError(f"Could not open the video stream {self.url}\n"
                                  "Is this computer connected to the car's WiFi?")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        """Try UDP, then TCP. A blocked UDP stream still "opens", so wait for a real frame."""
        for transport in ("udp", "tcp"):
            frames = self._decode(transport)
            try:
                self._store(next(frames))
            except (av.FFmpegError, IndexError, StopIteration):  # refused, silent or no video
                continue
            self._frames = frames
            print(f"Video stream opened over {transport.upper()}")
            return True
        return False

    def _decode(self, transport):
        """Yield frames as they arrive. The connection closes when this generator ends."""
        with av.open(self.url, options={"rtsp_transport": transport, **LOW_LATENCY},
                     timeout=(OPEN_TIMEOUT_S, READ_TIMEOUT_S)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"  # frame threading holds back one frame per thread
            stream.thread_count = 1
            stream.codec_context.flags |= Flags.low_delay
            for packet in container.demux(stream):
                try:
                    yield from packet.decode()
                except av.InvalidDataError:
                    pass  # damaged by packet loss: skip it

    def _store(self, frame):
        with self._lock:
            self._raw, self._timestamp = frame, time.perf_counter()
            self._arrivals.append(self._timestamp)

    def _run(self):
        while not self._stop.is_set():
            try:
                for frame in self._frames:
                    self._store(frame)
                    if self._stop.is_set():
                        break
            except av.FFmpegError:
                pass
            with self._lock:  # stream lost: the old timestamp tells the caller
                self._arrivals.clear()
            while not self._stop.wait(RECONNECT_WAIT_S) and not self._open():
                pass
        self._frames.close()  # closed here, never while a read is running

    def get_frame(self):
        """Newest (frame, timestamp); (None, 0.0) before the first frame arrives.

        timestamp is time.perf_counter() at arrival. The same frame is returned until
        a new one arrives, so compare timestamps. Copy the frame before drawing on it.
        """
        with self._lock:
            raw, timestamp = self._raw, self._timestamp
        if raw is not None and timestamp != self._converted[1]:
            image = cv2.resize(raw.to_ndarray(format="bgr24"), self.size)
            self._converted = (image, timestamp)
        return self._converted

    @property
    def fps(self):
        """Measured stream FPS, or 0.0 until enough frames have arrived."""
        with self._lock:
            if len(self._arrivals) < FPS_WINDOW:
                return 0.0
            return (len(self._arrivals) - 1) / (self._arrivals[-1] - self._arrivals[0])

    def release(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class UDPCarDriver:
    """Sends the current command to the car at a steady rate (the heartbeat).

    send_command() and send_raw() set the command; the background thread keeps
    repeating it until it is changed, so always end with stop_and_center() or close().
    """

    def __init__(self, config=None):
        self.hw = (config or load_config())["hardware"]
        self.address = (self.hw["car_ip"], self.hw["control_port"])
        self.straight = self.hw["steering_center"] + self.hw["steering_trim_byte"]
        self.steering, self.throttle = self.straight, self.hw["throttle_stop"]
        self._network_ok = True
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ commands
    def send_command(self, wheel_pct, speed_pct):
        """wheel 0 = full left, 50 = straight, 100 = full right; speed 0 = stop, 100 = max."""
        self.send_raw(self.wheel_to_byte(wheel_pct), self.speed_to_byte(speed_pct))

    def send_raw(self, steering_byte, throttle_byte):
        """Set raw packet bytes directly. For calibration: skips trim, deadband and limits.

        A changed command goes out at once. An unchanged one is left to the heartbeat, so
        calling this in a fast loop does not flood the car with packets.
        """
        command = clamp(int(steering_byte), 0, 255), clamp(int(throttle_byte), 0, 255)
        with self._lock:
            if command != (self.steering, self.throttle):
                self.steering, self.throttle = command
                self._send()

    def stop_and_center(self):
        """Repeat stop + straight, because a single UDP packet can get lost."""
        for _ in range(STOP_PACKETS):
            with self._lock:
                self.steering, self.throttle = self.straight, self.hw["throttle_stop"]
                self._send()  # always, even if the command did not change
            time.sleep(STOP_INTERVAL_S)

    # ------------------------------------------------------------- mapping
    def wheel_to_byte(self, wheel_pct):
        """50% is the trimmed center; each side then stretches to its own full lock."""
        side = (clamp(wheel_pct, 0, 100) - 50) / 50  # -1 = left, +1 = right
        lock = self.hw["steering_max"] if side > 0 else self.hw["steering_min"]
        return round(self.straight + abs(side) * (lock - self.straight))

    def speed_to_byte(self, speed_pct):
        """0% is a real stop; anything above it jumps over the deadband."""
        if speed_pct <= 0:
            return self.hw["throttle_stop"]
        low, high = self.hw["throttle_deadband_byte"], self.hw["throttle_max_byte"]
        return round(low + min(speed_pct, 100) / 100 * (high - low))

    # ------------------------------------------------------------- sending
    def _send(self):
        """Send the current command. The caller must hold the lock."""
        try:
            self._sock.sendto(build_packet(self.steering, self.throttle), self.address)
            self._network_ok = True
        except OSError as error:  # keep trying: WiFi may come back
            if self._network_ok:
                print(f"WARNING: cannot reach the car ({error})")
            self._network_ok = False

    def _heartbeat(self):
        interval = 1.0 / self.hw["heartbeat_hz"]
        next_send = time.perf_counter()
        while not self._stop.wait(max(0.0, next_send - time.perf_counter())):
            with self._lock:
                self._send()
            next_send = max(next_send + interval, time.perf_counter())

    # ------------------------------------------------------------- cleanup
    def close(self):
        try:
            self.stop_and_center()
        finally:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
