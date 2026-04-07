"""
Video Capture Module
====================
Supports three source types — all share the same interface:

  VideoCapture       — any V4L2 device, HDMI capture card, or video file
                       set video_source = 0  (or any integer index / file path)

  RealSenseCapture   — Intel RealSense D4xx / L500 series via librealsense SDK
                       set video_source = "realsense"
                       Uses the RGB colour stream only; depth is ignored.

Use create_capture() to get the right object for your source string.

Research mode (video files only):
  - Playback speed control (0.25× – 4×)
  - Frame-accurate seeking (±5 seconds with arrow keys)
  - Loop toggle
  - Progress / timeline metadata
"""

import cv2
import threading
import time
import logging
import numpy as np
from collections import deque
from typing import Optional, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Shared data packet
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FramePacket:
    frame: np.ndarray      # BGR, HxWx3
    frame_id: int
    timestamp: float


# ─────────────────────────────────────────────────────────────────────────────
# Standard V4L2 / file / capture-card backend
# ─────────────────────────────────────────────────────────────────────────────

class VideoCapture:
    """
    Thread-safe OpenCV capture.
    Works with any V4L2 device, HDMI capture card, or video file.
    Always keeps the buffer at the LATEST frame so callers never
    accumulate lag no matter how slowly they poll.

    When source is a video file, exposes research-mode controls:
      - playback_speed: 0.25 – 4.0
      - seek_relative(): jump ±N seconds
      - loop: bool
      - Progress metadata (progress_percent, elapsed, duration, etc.)
    """

    # Allowed speed steps for research mode
    SPEED_STEPS = [0.25, 0.5, 1.0, 2.0, 4.0]

    def __init__(self, source: Union[int, str],
                 width: int = 1920, height: int = 1080,
                 target_fps: int = 30, buffer_size: int = 4):
        self.source      = source
        self.width       = width
        self.height      = height
        self.target_fps  = target_fps
        self.buffer_size = buffer_size

        self._cap:          Optional[cv2.VideoCapture] = None
        self._frame_buffer: deque                      = deque(maxlen=buffer_size)
        self._frame_id:     int                        = 0
        self._lock          = threading.Lock()
        self._running       = False
        self._thread:       Optional[threading.Thread] = None

        self.actual_fps:    float = 0.0
        self._fps_counter:  int   = 0
        self._fps_timer:    float = time.time()

        # ── Research mode state ──────────────────────────────────────────────
        self.is_file_source: bool = isinstance(source, str) and not source.isdigit()
        self.playback_speed: float = 1.0
        self.loop: bool = True
        self._seek_lock = threading.Lock()
        self._pending_seek_frame: Optional[int] = None

        # Video file metadata (populated on start)
        self.total_frames: int = 0
        self.file_fps: float = 30.0
        self.duration_seconds: float = 0.0
        self.current_frame_pos: int = 0

    @property
    def progress_percent(self) -> float:
        if self.total_frames <= 0:
            return 0.0
        return min(100.0, (self.current_frame_pos / self.total_frames) * 100.0)

    @property
    def elapsed_seconds(self) -> float:
        if self.file_fps <= 0:
            return 0.0
        return self.current_frame_pos / self.file_fps

    def start(self) -> bool:
        import platform
        logger.info(f"Opening V4L2/OpenCV source: {self.source}")

        if self.is_file_source:
            # Video file — use default backend
            self._cap = cv2.VideoCapture(self.source)
        elif platform.system() == "Linux":
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.source)
        else:
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.source)

        if not self._cap.isOpened():
            logger.error(
                f"Cannot open source {self.source!r}.\n"
                f"  Run: python find_camera.py   to list available devices."
            )
            return False

        if self.is_file_source:
            # Read video metadata
            self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.file_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.duration_seconds = self.total_frames / self.file_fps if self.file_fps > 0 else 0
            logger.info(
                f"Video file: {self.total_frames} frames, "
                f"{self.file_fps:.1f} fps, {self.duration_seconds:.1f}s duration"
            )
        else:
            # Camera — set resolution / fps
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.target_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)  # kill internal lag

        actual_w   = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(f"Capture opened: {actual_w}×{actual_h} @ {actual_fps:.0f} fps")

        self._running = True
        self._thread  = threading.Thread(
            target=self._capture_loop, daemon=True, name="CaptureThread"
        )
        self._thread.start()
        return True

    def _capture_loop(self):
        last_frame_time = time.time()
        while self._running:
            # ── Handle pending seeks ─────────────────────────────────────────
            with self._seek_lock:
                if self._pending_seek_frame is not None:
                    target = max(0, min(self._pending_seek_frame, self.total_frames - 1))
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    self._pending_seek_frame = None
                    last_frame_time = time.time() # Reset timer after seek

            # ── Speed & Timing control for file sources ──────────────────────
            if self.is_file_source and self.file_fps > 0:
                effective_speed = min(1.0, self.playback_speed)
                target_delay = 1.0 / (self.file_fps * effective_speed)
                
                elapsed = time.time() - last_frame_time
                if elapsed < target_delay:
                    time.sleep(target_delay - elapsed)
                last_frame_time = time.time()

            ret, frame = self._cap.read()
            if not ret:
                if self.is_file_source:
                    if self.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame_pos = 0
                        continue
                    else:
                        # End of file, no loop — hold last frame
                        time.sleep(0.05)
                        continue
                logger.warning("Frame read failed, retrying…")
                time.sleep(0.05)
                continue

            # Track position for file sources
            if self.is_file_source:
                self.current_frame_pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

            packet = FramePacket(frame=frame, frame_id=self._frame_id,
                                 timestamp=time.time())
            with self._lock:
                self._frame_buffer.append(packet)
                self._frame_id += 1

            self._fps_counter += 1
            elapsed = time.time() - self._fps_timer
            if elapsed >= 1.0:
                self.actual_fps   = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_timer   = time.time()

            # ── Fast-forward: skip frames for speeds > 1× ────────────────────
            if self.is_file_source and self.playback_speed > 1.0:
                skip = int(self.playback_speed) - 1
                for _ in range(skip):
                    self._cap.grab()  # grab without decode — fast
                    if self.is_file_source:
                        self.current_frame_pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))

    def seek_relative(self, seconds: float):
        """Seek forward or backward by `seconds`. Only works for file sources."""
        if not self.is_file_source or self.file_fps <= 0:
            return
        frame_delta = int(seconds * self.file_fps)
        target = self.current_frame_pos + frame_delta
        with self._seek_lock:
            self._pending_seek_frame = target
        logger.info(f"Seeking {'+'if seconds>0 else ''}{seconds:.1f}s → frame {target}")

    def seek_to_percent(self, percent: float):
        """Seek to a percentage of the video. Only works for file sources."""
        if not self.is_file_source or self.total_frames <= 0:
            return
        target = int((percent / 100.0) * self.total_frames)
        with self._seek_lock:
            self._pending_seek_frame = target

    def cycle_speed(self, direction: int = 1):
        """Cycle playback speed up (+1) or down (-1) through SPEED_STEPS."""
        if not self.is_file_source:
            return
        try:
            idx = self.SPEED_STEPS.index(self.playback_speed)
        except ValueError:
            idx = 2  # default to 1.0×
        idx = max(0, min(len(self.SPEED_STEPS) - 1, idx + direction))
        self.playback_speed = self.SPEED_STEPS[idx]
        logger.info(f"Playback speed: {self.playback_speed}×")

    def get_latest_frame(self) -> Optional[FramePacket]:
        with self._lock:
            return self._frame_buffer[-1] if self._frame_buffer else None

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        logger.info("VideoCapture stopped")

    @property
    def is_running(self) -> bool:
        return self._running and bool(self._thread and self._thread.is_alive())


# ─────────────────────────────────────────────────────────────────────────────
# Intel RealSense colour-only backend
# ─────────────────────────────────────────────────────────────────────────────

class RealSenseCapture:
    """
    Reads the RGB colour stream from an Intel RealSense D4xx / L500 camera
    via the librealsense2 Python bindings.

    Depth is completely disabled — we configure only the Color stream so the
    camera behaves exactly like a plain USB webcam but with the native SDK
    path (no V4L2 UVC quirks, no format negotiation issues).
    """

    _RS_FORMAT = None

    def __init__(self, width: int = 1280, height: int = 720,
                 target_fps: int = 30, buffer_size: int = 4):
        self.width       = width
        self.height      = height
        self.target_fps  = target_fps
        self.buffer_size = buffer_size

        self._pipeline   = None
        self._frame_buffer: deque = deque(maxlen=buffer_size)
        self._frame_id:     int   = 0
        self._lock          = threading.Lock()
        self._running       = False
        self._thread:       Optional[threading.Thread] = None

        self.actual_fps:    float = 0.0
        self._fps_counter:  int   = 0
        self._fps_timer:    float = time.time()

        # Research mode stubs (not applicable for live cameras)
        self.is_file_source: bool = False
        self.playback_speed: float = 1.0
        self.loop: bool = False
        self.total_frames: int = 0
        self.file_fps: float = 0.0
        self.duration_seconds: float = 0.0
        self.current_frame_pos: int = 0
        self.progress_percent: float = 0.0
        self.elapsed_seconds: float = 0.0

    def start(self) -> bool:
        try:
            import pyrealsense2 as rs
        except ImportError:
            logger.error(
                "pyrealsense2 not installed.\n"
                "  pip install pyrealsense2\n"
                "  Or on Ubuntu: see setup_ubuntu.sh (adds librealsense apt repo)"
            )
            return False

        logger.info("Opening Intel RealSense colour stream…")

        ctx     = rs.context()
        devices = ctx.query_devices()
        if len(devices) == 0:
            logger.error(
                "No RealSense device found.\n"
                "  Check USB connection (USB 3.0 port required for D4xx).\n"
                "  Run: realsense-viewer   to verify hardware."
            )
            return False

        dev = devices[0]
        logger.info(
            f"Found: {dev.get_info(rs.camera_info.name)}  "
            f"S/N {dev.get_info(rs.camera_info.serial_number)}  "
            f"FW {dev.get_info(rs.camera_info.firmware_version)}"
        )

        self._pipeline = rs.pipeline()
        cfg            = rs.config()

        cfg.enable_stream(
            rs.stream.color,
            self.width, self.height,
            rs.format.bgr8,
            self.target_fps,
        )

        try:
            profile = self._pipeline.start(cfg)
        except RuntimeError as exc:
            logger.error(
                f"RealSense pipeline start failed: {exc}\n"
                f"  Requested: {self.width}×{self.height} @ {self.target_fps} fps\n"
                f"  Try: width=1280, height=720, target_fps=30  in config.py"
            )
            self._pipeline = None
            return False

        colour_profile = (
            profile.get_stream(rs.stream.color)
                   .as_video_stream_profile()
        )
        actual_w   = colour_profile.width()
        actual_h   = colour_profile.height()
        actual_fps = colour_profile.fps()
        logger.info(
            f"RealSense colour stream: {actual_w}×{actual_h} @ {actual_fps} fps  "
            f"(bgr8)"
        )

        self._running = True
        self._thread  = threading.Thread(
            target=self._capture_loop, daemon=True, name="RSCaptureThread"
        )
        self._thread.start()

        logger.info("✓ RealSense capture started")
        return True

    def _capture_loop(self):
        import pyrealsense2 as rs

        while self._running:
            try:
                frames       = self._pipeline.wait_for_frames(timeout_ms=5000)
                colour_frame = frames.get_color_frame()

                if not colour_frame:
                    continue

                bgr = np.asarray(colour_frame.get_data())

                packet = FramePacket(
                    frame=bgr.copy(),
                    frame_id=self._frame_id,
                    timestamp=time.time(),
                )
                with self._lock:
                    self._frame_buffer.append(packet)
                    self._frame_id += 1

                self._fps_counter += 1
                elapsed = time.time() - self._fps_timer
                if elapsed >= 1.0:
                    self.actual_fps   = self._fps_counter / elapsed
                    self._fps_counter = 0
                    self._fps_timer   = time.time()

            except Exception as exc:
                if self._running:
                    logger.warning(f"RealSense frame error: {exc}")
                time.sleep(0.05)

    def get_latest_frame(self) -> Optional[FramePacket]:
        with self._lock:
            return self._frame_buffer[-1] if self._frame_buffer else None

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._pipeline:
            try:
                self._pipeline.stop()
            except Exception:
                pass
        logger.info("RealSenseCapture stopped")

    @property
    def is_running(self) -> bool:
        return self._running and bool(self._thread and self._thread.is_alive())

    # Stubs for research mode interface compatibility
    def seek_relative(self, seconds: float): pass
    def seek_to_percent(self, percent: float): pass
    def cycle_speed(self, direction: int = 1): pass


# ─────────────────────────────────────────────────────────────────────────────
# Factory — pick the right backend automatically
# ─────────────────────────────────────────────────────────────────────────────

def create_capture(source, width: int = 1920, height: int = 1080,
                   target_fps: int = 30) -> "VideoCapture | RealSenseCapture":
    """
    Returns the appropriate capture object for `source`:

      create_capture(0)              → VideoCapture  (V4L2 /dev/video0)
      create_capture(2)              → VideoCapture  (V4L2 /dev/video2)
      create_capture("realsense")    → RealSenseCapture  (librealsense SDK)
      create_capture("/path/to.mp4") → VideoCapture  (video file, loops)
    """
    if isinstance(source, str) and source.lower() == "realsense":
        logger.info("Source = 'realsense' → using RealSenseCapture backend")
        return RealSenseCapture(
            width=width,
            height=height,
            target_fps=target_fps,
        )

    # Integer or file path → standard OpenCV / V4L2
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass  # keep as string (file path)

    return VideoCapture(
        source=source,
        width=width,
        height=height,
        target_fps=target_fps,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Camera discovery (called by find_camera.py)
# ─────────────────────────────────────────────────────────────────────────────

def discover_cameras(max_index: int = 10) -> list:
    """Probe V4L2 indices AND check for a connected RealSense device."""
    import platform

    print("\n" + "=" * 60)
    print("CAMERA DISCOVERY")
    print("=" * 60)
    print()

    found = []

    # ── RealSense ─────────────────────────────────────────────────────────────
    print("  Checking for Intel RealSense…")
    try:
        import pyrealsense2 as rs
        ctx = rs.context()
        devs = ctx.query_devices()
        if len(devs) > 0:
            dev = devs[0]
            name = dev.get_info(rs.camera_info.name)
            sn   = dev.get_info(rs.camera_info.serial_number)
            print(f"  ✓ RealSense: {name}  (S/N {sn})")
            print(f"      → set  video_source = \"realsense\"  in config.py")
            found.append({"source": "realsense", "name": name})
        else:
            print("    No RealSense device found (pyrealsense2 installed but no camera)")
    except ImportError:
        print("    pyrealsense2 not installed — skipping RealSense check")
        print("    Install:  pip install pyrealsense2")

    print()

    # ── V4L2 / OpenCV indices ─────────────────────────────────────────────────
    print(f"  Scanning V4L2/OpenCV indices 0–{max_index - 1}…")
    is_linux = platform.system() == "Linux"

    for i in range(max_index):
        cap = (cv2.VideoCapture(i, cv2.CAP_V4L2) if is_linux
               else cv2.VideoCapture(i, cv2.CAP_DSHOW))
        if not cap.isOpened():
            cap = cv2.VideoCapture(i)

        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"  ✓ Index {i}: {w}×{h} @ {fps:.0f} fps")
                found.append({"source": i, "width": w, "height": h, "fps": fps})
                cv2.imshow(f"Camera {i} — press any key", frame)
                cv2.waitKey(1200)
                cv2.destroyAllWindows()
            cap.release()

    print()
    print(f"  Found {len(found)} source(s) total")
    print("=" * 60)
    return found


if __name__ == "__main__":
    discover_cameras()
