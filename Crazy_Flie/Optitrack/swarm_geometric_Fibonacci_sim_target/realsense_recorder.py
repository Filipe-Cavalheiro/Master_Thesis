"""
Records an Intel RealSense D4xx camera (color, optionally depth) during a
flight, from the flight script itself (same recording as
Papers/WIP_paper/realsense/record_realsense.py, but started / stopped by the
flight and time-synced with its trajectory log).

Files written next to the trajectory log (<log> = trajectory_<timestamp>):

    <log>_realsense_color.mp4   RGB video
    <log>_realsense_depth.mp4   colorized depth video   (REALSENSE_DEPTH)
    <log>_realsense.db3         raw color + depth, ROS 2 bag (REALSENSE_BAG;
                                open with realsense-viewer or pyrealsense2)
    <log>_realsense.csv         one row per video frame:
                                frame, mono_s, rs_timestamp_ms
    <log>_realsense.json        settings + "flight_log_t0_monotonic"

mono_s is time.monotonic() at frame arrival (same clock as TrajectoryLogger),
so a frame's time in the trajectory log is mono_s - flight_log_t0_monotonic.
Row k of the CSV is frame k of the mp4 files.

The camera runs in its own thread and never interferes with the flight:
a missing camera / pyrealsense2 / opencv only prints a warning, and every
error is caught and counted.

Use in a flight script (a disabled recorder does nothing, no None checks):

    rs_rec = start_realsense(log_path, REALSENSE_VIDEO, ...)   # before NatNet / connecting
    rs_rec.wait_ready()                                         # before arming
    rs_rec.mark_flight_start(logger.start_time)                 # with the trajectory log
    rs_rec.stop()                                               # after landing (also at exit)

Scripts without a trajectory log use video_log_path(__file__):
Results/<script>_video_<timestamp>/video_<timestamp>_realsense_*.
"""

import atexit
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path


def video_log_path(script_file, output_dir=None):
    """Run folder for a script without a trajectory log: Results/<script>_video_<timestamp>/video_<timestamp>.csv."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    script = Path(script_file).resolve()
    if output_dir is None:
        # the repository Results folder (next to Crazy_Flie/)
        output_dir = next((d / "Results" for d in script.parents if (d / "Crazy_Flie").is_dir()),
                          script.parent / "Results")
    return Path(output_dir) / f"{script.stem}_video_{timestamp}" / f"video_{timestamp}.csv"


def start_realsense(trajectory_path, enabled=True, width=640, height=480, fps=30, depth=True, bag=False):
    """Start recording now (non-blocking) and stop at exit; enabled=False gives a recorder that does nothing."""
    rec = RealSenseRecorder(trajectory_path, width=width, height=height, fps=fps,
                            depth=depth, bag=bag, enabled=enabled)
    rec.start()
    atexit.register(rec.stop)
    return rec


class RealSenseRecorder:
    def __init__(self, trajectory_path, width=640, height=480, fps=30,
                 depth=True, bag=False, warmup_s=1.0, enabled=True):
        self.enabled = enabled
        p = Path(trajectory_path)
        self.stem = p.with_name(p.stem + "_realsense")
        self.width, self.height, self.fps = width, height, fps
        self.depth, self.bag, self.warmup_s = depth, bag, warmup_s
        self.stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.thread = None
        self.n = 0
        self.errors = 0
        self.failed = None
        self.meta = {"width": width, "height": height, "fps": fps, "depth": depth, "bag": bag,
                     "created_monotonic": time.monotonic(), "flight_log_t0_monotonic": None,
                     "csv": "frame, mono_s (time.monotonic at arrival), rs_timestamp_ms (camera clock)"}

    # ---------------- Control ----------------
    def start(self):
        """Open the camera and start recording in a background thread (non-blocking)."""
        if not self.enabled:
            return
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(target=self._run, name="realsense", daemon=True)
        self.thread.start()

    def wait_ready(self, timeout=10.0):
        """Wait until frames are being written. Returns False (and the flight goes on) if not."""
        if not self.enabled or self.thread is None:
            return False
        ok = self.ready_evt.wait(timeout) and self.failed is None
        if not ok:
            print(f"WARNING: RealSense not recording ({self.failed or 'timeout'}); flying without video.")
        return ok

    def mark_flight_start(self, t0_monotonic):
        """Time origin of the trajectory log (TrajectoryLogger.start_time)."""
        if not self.enabled:
            return
        self.meta["flight_log_t0_monotonic"] = t0_monotonic
        self._write_meta()

    def stop(self):
        if self.thread is None:
            return
        self.stop_evt.set()
        self.thread.join(timeout=5.0)
        self.thread = None
        self.meta.update({"frames": self.n, "errors": self.errors, "failed": self.failed})
        self._write_meta()
        if self.failed is None:
            print(f"RealSense: {self.n} frames -> {self.stem}_color.mp4")

    # ---------------- Internals ----------------
    def _write_meta(self):
        try:
            Path(f"{self.stem}.json").write_text(json.dumps(self.meta, indent=2))
        except Exception:
            self.errors += 1

    def _run(self):
        pipeline = None
        writers = []
        csv_file = None
        try:
            import cv2
            import numpy as np
            import pyrealsense2 as rs

            ctx = rs.context()
            devices = ctx.query_devices()
            if len(devices) == 0:
                raise RuntimeError("no RealSense device found (check the USB 3 connection)")
            dev = devices[0]
            serial = dev.get_info(rs.camera_info.serial_number)
            usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            print(f"RealSense: {dev.get_info(rs.camera_info.name)} (S/N {serial}, USB {usb})")
            if usb.startswith("2"):
                print("WARNING: RealSense on USB 2 - use a USB 3 port/cable for higher resolutions or frame rates.")
            self.meta.update({"device": dev.get_info(rs.camera_info.name), "serial": serial, "usb": usb})

            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            if self.depth:
                cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            if self.bag:
                cfg.enable_record_to_file(f"{self.stem}.db3")

            pipeline = rs.pipeline(ctx)
            pipeline.start(cfg)

            # Let auto-exposure settle before writing the videos.
            t_end = time.monotonic() + self.warmup_s
            while time.monotonic() < t_end and not self.stop_evt.is_set():
                pipeline.wait_for_frames()

            size = (self.width, self.height)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            color_writer = cv2.VideoWriter(f"{self.stem}_color.mp4", fourcc, self.fps, size)
            writers.append(color_writer)
            if self.depth:
                depth_writer = cv2.VideoWriter(f"{self.stem}_depth.mp4", fourcc, self.fps, size)
                writers.append(depth_writer)
                colorizer = rs.colorizer()

            csv_file = open(f"{self.stem}.csv", "w", newline="")
            rows = csv.writer(csv_file)
            rows.writerow(["frame", "mono_s", "rs_timestamp_ms"])
            self._write_meta()
            self.ready_evt.set()

            last_flush = time.monotonic()
            while not self.stop_evt.is_set():
                try:
                    ok, frames = pipeline.try_wait_for_frames(1000)
                    if not ok:
                        self.errors += 1
                        continue
                    t = time.monotonic()
                    color = frames.get_color_frame()
                    depth = frames.get_depth_frame() if self.depth else None
                    if not color or (self.depth and not depth):
                        continue
                    color_writer.write(np.asanyarray(color.get_data()))
                    if self.depth:
                        depth_img = np.asanyarray(colorizer.colorize(depth).get_data())
                        depth_writer.write(np.ascontiguousarray(depth_img[:, :, ::-1]))  # RGB -> BGR
                    rows.writerow([self.n, f"{t:.6f}", f"{color.get_timestamp():.3f}"])
                    self.n += 1
                    if t - last_flush > 1.0:
                        csv_file.flush()
                        last_flush = t
                except Exception:
                    self.errors += 1
                    time.sleep(0.01)
        except Exception as e:
            self.failed = f"{type(e).__name__}: {e}"
            self.ready_evt.set()
        finally:
            for w in writers:
                try:
                    w.release()
                except Exception:
                    pass
            if csv_file is not None:
                csv_file.close()
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass
