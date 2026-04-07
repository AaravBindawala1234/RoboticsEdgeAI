"""
Display Module — Premium Tactical UI
======================================
Renders the real-time video feed with detection overlays and VLM results panel.
Designed for maximum situational awareness with a polished, dark-themed aesthetic.

Features:
  • Gradient header bar with system health indicators
  • Tactical corner-bracket bounding boxes with pulsing glow
  • Card-based results panel with thumbnails and severity badges
  • Research mode overlay: timeline bar, speed indicator, frame counter
  • Relative timestamps ("2s ago", "15s ago")
  • Smooth animations and micro-interactions
"""

import cv2
import numpy as np
import time
import threading
import logging
import os
import math
from collections import deque
from typing import List, Optional, Dict, Tuple
from detector import Detection

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Font settings
# ─────────────────────────────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SMALL = cv2.FONT_HERSHEY_PLAIN

# ─────────────────────────────────────────────────────────────────────────────
# Premium colour palette (BGR)
# ─────────────────────────────────────────────────────────────────────────────
C = {
    # Base tones
    "white":      (255, 255, 255),
    "black":      (0,   0,   0),
    "bg":         (14,  14,  18),       # Near-black
    "panel":      (22,  22,  28),       # Slightly lighter panel
    "card":       (30,  30,  38),       # Card background
    "line":       (45,  45,  55),       # Separator lines
    "line_light": (60,  60,  72),

    # Accent & brand
    "accent":     (80, 220, 120),       # Vibrant green
    "accent_dim": (40, 130,  70),       # Muted green
    "accent_bg":  (20,  50,  30),       # Dark green tint

    # Status
    "pending":    (130, 130, 140),      # Grey
    "queued":     (200, 160,  40),      # Amber
    "analyzing":  (50, 170, 255),       # Bright blue
    "done_ok":    (80, 210, 100),       # Green
    "done_bad":   (60,  50, 230),       # Red

    # Severity
    "critical":   (30,  30, 255),       # Bright red
    "high":       (40, 100, 255),       # Orange-red
    "medium":     (40, 200, 255),       # Yellow-orange
    "low":        (80, 210, 140),       # Teal green
    "none":       (80, 170,  90),       # Muted green
    "hostile":    (30,  30, 255),
    "suspicious": (40, 120, 255),
    "immediate":  (30,  30, 255),
    "unknown":    (130, 130, 140),

    # Research mode
    "timeline_bg":    (25,  25,  32),
    "timeline_fill":  (80, 220, 120),
    "timeline_knob":  (255, 255, 255),
    "speed_badge":    (200, 160,  40),

    # Health indicators
    "health_good":    (80, 220, 120),
    "health_warn":    (40, 200, 255),
    "health_bad":     (40,  50, 230),

    # Text
    "text_primary":   (235, 235, 240),
    "text_secondary": (160, 160, 170),
    "text_dim":       (100, 100, 110),
}

SEVERITY_COLOR_MAP = {
    "critical":   C["critical"],
    "high":       C["high"],
    "medium":     C["medium"],
    "low":        C["low"],
    "none":       C["none"],
    "hostile":    C["hostile"],
    "suspicious": C["suspicious"],
    "immediate":  C["immediate"],
    "unknown":    C["unknown"],
    "confirmed":  C["done_bad"],
}


def get_severity_color(result: dict) -> Tuple[int, int, int]:
    """Extract severity from VLM result dict and return corresponding color."""
    if result is None:
        return C["pending"]
    for key in ("severity", "threat_level", "priority", "condition"):
        val = result.get(key, "").lower() if result.get(key) else ""
        if val in SEVERITY_COLOR_MAP:
            return SEVERITY_COLOR_MAP[val]
    if result.get("fault_confirmed") or result.get("threat_confirmed") or \
       result.get("survivor_found") or result.get("alert_required"):
        return C["done_bad"]
    return C["done_ok"]


def _relative_time(timestamp: float) -> str:
    """Convert a timestamp to a human-readable relative time."""
    delta = time.time() - timestamp
    if delta < 2:
        return "just now"
    elif delta < 60:
        return f"{int(delta)}s ago"
    elif delta < 3600:
        return f"{int(delta / 60)}m ago"
    else:
        return time.strftime("%H:%M", time.localtime(timestamp))


def _format_duration(seconds: float) -> str:
    """Format seconds as M:SS."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m}:{s:02d}"


def _blend_color(c1: Tuple, c2: Tuple, t: float) -> Tuple[int, int, int]:
    """Linearly interpolate between two BGR colours. t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def put_text_outlined(img, text, pos, font_scale=0.5, color=C["white"],
                      thickness=1, outline_color=C["black"], outline_thickness=3):
    """Draw text with an outline for visibility over any background."""
    x, y = pos
    cv2.putText(img, text, (x, y), FONT, font_scale, outline_color,
                outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, font_scale, color,
                thickness, cv2.LINE_AA)


def put_text_shadow(img, text, pos, font_scale=0.45, color=C["text_primary"],
                    thickness=1):
    """Draw text with a subtle shadow for depth."""
    x, y = pos
    cv2.putText(img, text, (x + 1, y + 1), FONT, font_scale,
                (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, font_scale, color,
                thickness, cv2.LINE_AA)


def wrap_text(text: str, max_chars: int = 38) -> List[str]:
    """Word-wrap text to fit within panel."""
    words = text.split()
    lines = []
    current = ""
    for w in words:
        if len(current) + len(w) + 1 <= max_chars:
            current += (" " if current else "") + w
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines if lines else [""]


def draw_gradient_rect(img, x1, y1, x2, y2, color_top, color_bottom):
    """Draw a vertical gradient filled rectangle."""
    h = y2 - y1
    if h <= 0:
        return
    for i in range(h):
        t = i / max(1, h - 1)
        color = _blend_color(color_top, color_bottom, t)
        cv2.line(img, (x1, y1 + i), (x2, y1 + i), color, 1)


def draw_tactical_box(img, x1, y1, x2, y2, color, thickness=2,
                      corner_len=15, glow=False, glow_intensity=0.0):
    """
    Draw tactical-style corner brackets instead of full rectangles.
    Optionally adds a glow effect for active detections.
    """
    corner_len = min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3)

    if glow and glow_intensity > 0:
        # Glow effect — draw thicker, semi-transparent lines underneath
        overlay = img.copy()
        glow_t = max(thickness + 4, 6)
        glow_color = _blend_color(color, C["white"], 0.3)
        # Draw glow corners
        _draw_corners(overlay, x1, y1, x2, y2, glow_color, glow_t, corner_len)
        alpha = 0.15 * glow_intensity
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Draw main corner brackets
    _draw_corners(img, x1, y1, x2, y2, color, thickness, corner_len)

    # Draw thin connecting lines between corners (subtle)
    thin = max(1, thickness - 1)
    dim_color = _blend_color(color, C["black"], 0.6)
    # Top
    cv2.line(img, (x1 + corner_len, y1), (x2 - corner_len, y1), dim_color, 1)
    # Bottom
    cv2.line(img, (x1 + corner_len, y2), (x2 - corner_len, y2), dim_color, 1)
    # Left
    cv2.line(img, (x1, y1 + corner_len), (x1, y2 - corner_len), dim_color, 1)
    # Right
    cv2.line(img, (x2, y1 + corner_len), (x2, y2 - corner_len), dim_color, 1)


def _draw_corners(img, x1, y1, x2, y2, color, thickness, corner_len):
    """Draw the four corner brackets."""
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thickness)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thickness)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thickness)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thickness)


def draw_mini_bar(img, x, y, width, height, value, max_value, color, bg_color=None):
    """Draw a small horizontal bar graph indicator."""
    if bg_color is None:
        bg_color = C["line"]
    cv2.rectangle(img, (x, y), (x + width, y + height), bg_color, -1)
    fill_w = int((value / max(max_value, 1)) * width)
    fill_w = max(0, min(fill_w, width))
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + height), color, -1)


def draw_confidence_arc(img, cx, cy, radius, confidence, color, thickness=2):
    """Draw a small circular arc showing confidence percentage."""
    angle = int(confidence * 360)
    cv2.ellipse(img, (cx, cy), (radius, radius), -90, 0, angle, color, thickness)
    # Background ring
    cv2.ellipse(img, (cx, cy), (radius, radius), -90, angle, 360, C["line"], 1)


class DisplayManager:
    """
    Premium tactical display renderer.

    Layout:
      ┌─────────────────────────────┬──────────────┐
      │                             │  Status Bar  │
      │     Video Feed              │  ──────────  │
      │     (with tactical boxes)   │  VLM Results │
      │                             │  (cards)     │
      │                             │              │
      ├─────────────────────────────┤              │
      │  [Research Timeline Bar]    │              │
      └─────────────────────────────┴──────────────┘
    """

    TIMELINE_HEIGHT = 36       # Height of the research mode timeline bar

    def __init__(self, display_width: int = 1280, display_height: int = 720,
                 panel_width: int = 400, window_title: str = "Drone Analysis System",
                 max_results: int = 8, save_dir: str = "detections",
                 save_detections: bool = True, record_path: Optional[str] = None,
                 record_fps: float = 30.0):
        self.display_width = display_width
        self.display_height = display_height
        self.panel_width = panel_width
        self.video_width = display_width - panel_width
        self.window_title = window_title
        self.max_results = max_results
        self.save_dir = save_dir
        self.save_detections = save_detections
        
        self.video_writer = None
        if record_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(record_path, fourcc, record_fps, (display_width, display_height))

        # Results log (thread-safe)
        self._results: deque = deque(maxlen=max_results)
        self._results_lock = threading.Lock()

        # All active detections from last YOLO pass
        self._current_detections: List[Detection] = []
        self._det_lock = threading.Lock()

        # Stats
        self.display_fps: float = 0.0
        self._fps_counter: int = 0
        self._fps_timer: float = time.time()

        # Save setup
        if save_detections:
            os.makedirs(save_dir, exist_ok=True)

        # Alert state
        self._alert_active: bool = False
        self._alert_until: float = 0.0

        # Animation state
        self._start_time = time.time()

    def update_detections(self, detections: List[Detection]):
        """Called by main loop with latest YOLO detections."""
        with self._det_lock:
            self._current_detections = detections

    def add_vlm_result(self, detection: Detection):
        """Called when a VLM analysis completes. Saves crop if enabled."""
        with self._results_lock:
            self._results.appendleft(detection)

        # Save crop to disk
        if self.save_detections and detection.crop is not None:
            severity = "unknown"
            if detection.vlm_result:
                for k in ("severity", "threat_level", "priority"):
                    if detection.vlm_result.get(k):
                        severity = detection.vlm_result[k]
                        break
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"{ts}_{detection.label}_{severity}_{detection.frame_id}.jpg"
            path = os.path.join(self.save_dir, fname)
            cv2.imwrite(path, detection.crop)
            logger.debug(f"Saved detection: {path}")

        # Trigger visual alert for high severity
        if detection.vlm_result:
            severity = detection.vlm_result.get(
                "severity", detection.vlm_result.get("threat_level", "")
            )
            if severity in ("critical", "high", "hostile", "immediate"):
                self._alert_active = True
                self._alert_until = time.time() + 3.0
                try:
                    import platform
                    if platform.system() == "Linux":
                        import subprocess
                        subprocess.Popen(
                            ["paplay", "/usr/share/sounds/freedesktop/stereo/bell.oga"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                    else:
                        import winsound
                        winsound.Beep(1000, 300)
                except Exception:
                    pass

    def render(self, frame: np.ndarray, capture_fps: float, detect_ms: float,
               vlm_queued: int, vlm_total: int, vlm_latency_ms: float,
               use_case: str, frame_id: int,
               # Research mode params
               research_mode: bool = False,
               playback_speed: float = 1.0,
               progress_percent: float = 0.0,
               elapsed_seconds: float = 0.0,
               duration_seconds: float = 0.0,
               is_file_source: bool = False,
               # Extended stats
               success_rate: float = 1.0,
               p95_latency_ms: float = 0.0,
               ) -> np.ndarray:
        """Compose the full display frame."""
        now = time.time()

        # Calculate video area height (leave room for timeline in research mode)
        timeline_h = self.TIMELINE_HEIGHT if research_mode else 0
        video_h = self.display_height - timeline_h

        # Resize video to fit panel
        frame_resized = cv2.resize(frame, (self.video_width, video_h))

        # Draw detection overlays on video
        with self._det_lock:
            dets = list(self._current_detections)

        for det in dets:
            self._draw_detection(frame_resized, det, frame.shape[1], frame.shape[0],
                                 video_h)

        # Alert flash overlay
        if self._alert_active:
            if now < self._alert_until:
                alpha = abs(math.sin(now * 8)) * 0.25
                overlay = frame_resized.copy()
                cv2.rectangle(overlay, (0, 0), (self.video_width, video_h),
                              C["critical"], -1)
                cv2.addWeighted(overlay, alpha, frame_resized, 1 - alpha, 0,
                                frame_resized)
                # Draw border flash
                border_alpha = abs(math.sin(now * 6)) * 0.8
                border_color = _blend_color(C["critical"], C["black"], 1 - border_alpha)
                cv2.rectangle(frame_resized, (0, 0),
                              (self.video_width - 1, video_h - 1), border_color, 3)
            else:
                self._alert_active = False

        # Research mode badge on video
        if research_mode:
            self._draw_research_badge(frame_resized)

        # Build right panel
        panel = self._build_panel(use_case, capture_fps, detect_ms, vlm_queued,
                                  vlm_total, vlm_latency_ms, frame_id,
                                  success_rate, p95_latency_ms, research_mode,
                                  playback_speed, is_file_source)

        # Combine video + panel
        canvas = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)
        canvas[:video_h, :self.video_width] = frame_resized
        canvas[:self.display_height, self.video_width:] = panel[:self.display_height]

        # Research mode timeline
        if research_mode:
            self._draw_timeline(canvas, video_h, progress_percent,
                                elapsed_seconds, duration_seconds, playback_speed)

        # Divider line (gradient)
        for dy in range(self.display_height):
            t = dy / max(1, self.display_height - 1)
            color = _blend_color(C["accent"], C["accent_dim"], t)
            canvas[dy, self.video_width] = color
            canvas[dy, self.video_width + 1] = _blend_color(color, C["black"], 0.5)

        # FPS counter (bottom-left)
        self._fps_counter += 1
        elapsed = now - self._fps_timer
        if elapsed >= 1.0:
            self.display_fps = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_timer = now

        if not research_mode:
            put_text_outlined(canvas, f"Display: {self.display_fps:.0f} FPS",
                              (8, self.display_height - 12), 0.38, C["accent_dim"])

        return canvas

    # ─────────────────────────────────────────────────────────────────────────
    # Detection overlay — tactical corner brackets
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_detection(self, frame: np.ndarray, det: Detection,
                        orig_w: int, orig_h: int, display_h: int):
        """Draw tactical bounding box and label for a detection."""
        scale_x = self.video_width / orig_w
        scale_y = display_h / orig_h

        x1, y1, x2, y2 = det.bbox
        dx1 = int(x1 * scale_x)
        dy1 = int(y1 * scale_y)
        dx2 = int(x2 * scale_x)
        dy2 = int(y2 * scale_y)

        # Determine color from status/result
        if det.vlm_status == "done" and det.vlm_result:
            color = get_severity_color(det.vlm_result)
        elif det.vlm_status == "analyzing":
            color = C["analyzing"]
        elif det.vlm_status == "queued":
            color = C["queued"]
        else:
            color = C["pending"]

        # Glow effect for "analyzing" state
        is_analyzing = det.vlm_status == "analyzing"
        glow_intensity = abs(math.sin(time.time() * 3)) if is_analyzing else 0.0

        # Tactical box
        thickness = 2 if det.vlm_status != "done" else 3
        draw_tactical_box(frame, dx1, dy1, dx2, dy2, color, thickness,
                          corner_len=18, glow=is_analyzing,
                          glow_intensity=glow_intensity)

        # ── Label pill ───────────────────────────────────────────────────────
        label_parts = [det.label.upper()]
        if det.track_id >= 0:
            label_parts.append(f"#{det.track_id}")

        # Animated dots for "analyzing" state
        if is_analyzing:
            dots = int(time.time() * 3) % 4
            label_parts.append("." * dots)

        label_text = " ".join(label_parts)
        conf_text = f"{det.confidence:.0%}"
        full_text = f"{label_text}  {conf_text}"

        (tw, th), _ = cv2.getTextSize(full_text, FONT, 0.42, 1)

        # Label background pill
        lx = dx1
        ly = max(dy1 - 8, th + 8)
        pill_x1, pill_y1 = lx - 2, ly - th - 5
        pill_x2, pill_y2 = lx + tw + 6, ly + 4

        # Draw pill with slight transparency
        overlay = frame.copy()
        cv2.rectangle(overlay, (pill_x1, pill_y1), (pill_x2, pill_y2),
                      C["black"], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x2, pill_y2), color, 1)

        # Color stripe on left side of pill
        cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x1 + 3, pill_y2), color, -1)

        put_text_shadow(frame, full_text, (lx + 5, ly - 1), 0.42, C["text_primary"])

        # ── Confidence arc (small circle beside the label) ───────────────────
        arc_x = pill_x2 + 12
        arc_y = (pill_y1 + pill_y2) // 2
        if arc_x + 8 < self.video_width:
            draw_confidence_arc(frame, arc_x, arc_y, 7, det.confidence, color, 2)

        # ── VLM result label beneath box ─────────────────────────────────────
        if det.vlm_status == "done" and det.vlm_result:
            result = det.vlm_result
            lines = []
            for k in ("severity", "threat_level", "priority", "fault_type",
                       "entity_type", "species"):
                if result.get(k):
                    lines.append(str(result[k]).upper())
                    break
            if result.get("fault_confirmed") or result.get("threat_confirmed"):
                lines.insert(0, "⚠ CONFIRMED")
            elif result.get("fault_confirmed") is False:
                lines.insert(0, "✓ CLEAR")

            for i, line in enumerate(lines[:2]):
                (tw2, th2), _ = cv2.getTextSize(line, FONT, 0.38, 1)
                ry = dy2 + 16 + i * 18
                if ry + 4 < display_h:
                    # Background
                    overlay2 = frame.copy()
                    cv2.rectangle(overlay2, (dx1 - 2, ry - th2 - 3),
                                  (dx1 + tw2 + 6, ry + 4), C["black"], -1)
                    cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)
                    put_text_shadow(frame, line, (dx1 + 1, ry), 0.38, color)

    # ─────────────────────────────────────────────────────────────────────────
    # Research mode badge
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_research_badge(self, frame: np.ndarray):
        """Draw 'RESEARCH MODE' badge in top-left of video."""
        badge_text = "RESEARCH MODE"
        (tw, th), _ = cv2.getTextSize(badge_text, FONT, 0.5, 2)
        bx, by = 12, 12
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx - 4, by - 2), (bx + tw + 8, by + th + 8),
                      C["black"], -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        # Border
        cv2.rectangle(frame, (bx - 4, by - 2), (bx + tw + 8, by + th + 8),
                      C["accent"], 1)
        # Text
        cv2.putText(frame, badge_text, (bx + 2, by + th + 2), FONT, 0.5,
                    C["accent"], 2, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────────────────────
    # Timeline bar (research mode)
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_timeline(self, canvas: np.ndarray, y_start: int,
                       progress: float, elapsed: float, duration: float,
                       speed: float):
        """Draw the scrub timeline at the bottom of the video area."""
        th = self.TIMELINE_HEIGHT
        vw = self.video_width
        y = y_start

        # Background
        draw_gradient_rect(canvas, 0, y, vw, y + th,
                           C["timeline_bg"], (10, 10, 14))

        # Top border line
        cv2.line(canvas, (0, y), (vw, y), C["line"], 1)

        # ── Progress bar ─────────────────────────────────────────────────────
        bar_x1 = 80
        bar_x2 = vw - 120
        bar_y = y + th // 2
        bar_h = 6

        # Background track
        cv2.rectangle(canvas, (bar_x1, bar_y - bar_h // 2),
                      (bar_x2, bar_y + bar_h // 2), C["line"], -1)
        # Rounded ends
        cv2.circle(canvas, (bar_x1, bar_y), bar_h // 2, C["line"], -1)
        cv2.circle(canvas, (bar_x2, bar_y), bar_h // 2, C["line"], -1)

        # Fill
        fill_x = bar_x1 + int((progress / 100.0) * (bar_x2 - bar_x1))
        fill_x = max(bar_x1, min(fill_x, bar_x2))
        if fill_x > bar_x1:
            cv2.rectangle(canvas, (bar_x1, bar_y - bar_h // 2),
                          (fill_x, bar_y + bar_h // 2), C["timeline_fill"], -1)
            cv2.circle(canvas, (bar_x1, bar_y), bar_h // 2,
                       C["timeline_fill"], -1)

        # Knob
        cv2.circle(canvas, (fill_x, bar_y), 7, C["timeline_knob"], -1)
        cv2.circle(canvas, (fill_x, bar_y), 7, C["accent"], 1)
        cv2.circle(canvas, (fill_x, bar_y), 3, C["accent"], -1)

        # ── Time labels ──────────────────────────────────────────────────────
        elapsed_str = _format_duration(elapsed)
        duration_str = _format_duration(duration)
        put_text_shadow(canvas, elapsed_str, (10, bar_y + 4), 0.4, C["text_primary"])
        put_text_shadow(canvas, duration_str, (bar_x2 + 10, bar_y + 4), 0.4,
                        C["text_secondary"])

        # ── Speed badge ──────────────────────────────────────────────────────
        if speed != 1.0:
            speed_text = f"{speed}x"
            (sw, sh), _ = cv2.getTextSize(speed_text, FONT, 0.4, 1)
            sx = vw - sw - 18
            sy = y + 8
            cv2.rectangle(canvas, (sx - 4, sy - 1), (sx + sw + 4, sy + sh + 5),
                          C["speed_badge"], -1)
            cv2.putText(canvas, speed_text, (sx, sy + sh + 1), FONT, 0.4,
                        C["black"], 1, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────────────────────
    # Right panel
    # ─────────────────────────────────────────────────────────────────────────

    def _build_panel(self, use_case: str, capture_fps: float, detect_ms: float,
                     vlm_queued: int, vlm_total: int, vlm_latency_ms: float,
                     frame_id: int, success_rate: float = 1.0,
                     p95_latency_ms: float = 0.0, research_mode: bool = False,
                     playback_speed: float = 1.0,
                     is_file_source: bool = False) -> np.ndarray:
        """Build the right-side information panel."""
        panel = np.full((self.display_height, self.panel_width, 3),
                        C["bg"], dtype=np.uint8)
        pw = self.panel_width
        y = 0

        # ── Gradient header bar ──────────────────────────────────────────────
        header_h = 42
        draw_gradient_rect(panel, 0, 0, pw, header_h,
                           (35, 45, 30), (18, 22, 16))
        # Title
        cv2.putText(panel, "DRONE ANALYSIS", (12, 18), FONT, 0.48,
                    C["accent"], 1, cv2.LINE_AA)
        cv2.putText(panel, "SYSTEM", (12, 34), FONT, 0.48,
                    C["accent_dim"], 1, cv2.LINE_AA)

        # System health dot
        if capture_fps >= 20:
            health_color = C["health_good"]
        elif capture_fps >= 10:
            health_color = C["health_warn"]
        else:
            health_color = C["health_bad"]
        cv2.circle(panel, (pw - 18, 20), 5, health_color, -1)
        cv2.circle(panel, (pw - 18, 20), 5, C["white"], 1)

        y = header_h + 2

        # ── Use case badge ───────────────────────────────────────────────────
        uc_text = f"MODE: {use_case.upper()}"
        cv2.rectangle(panel, (6, y), (pw - 6, y + 22), C["accent_bg"], -1)
        cv2.rectangle(panel, (6, y), (pw - 6, y + 22), C["accent_dim"], 1)
        put_text_shadow(panel, uc_text, (12, y + 16), 0.4, C["accent"])
        y += 28

        # ── Stats section ────────────────────────────────────────────────────
        cv2.line(panel, (6, y), (pw - 6, y), C["line"], 1)
        y += 6

        # Row 1: Feed FPS with mini bar
        put_text_shadow(panel, "FEED", (10, y + 12), 0.35, C["text_dim"])
        fps_str = f"{capture_fps:.0f} FPS"
        put_text_shadow(panel, fps_str, (50, y + 12), 0.38, C["text_primary"])
        draw_mini_bar(panel, 130, y + 3, 60, 8, capture_fps, 60, C["accent"])
        y += 18

        # Row 2: YOLO latency with mini bar
        put_text_shadow(panel, "YOLO", (10, y + 12), 0.35, C["text_dim"])
        yolo_str = f"{detect_ms:.0f}ms"
        yolo_color = C["health_good"] if detect_ms < 50 else (
            C["health_warn"] if detect_ms < 100 else C["health_bad"]
        )
        put_text_shadow(panel, yolo_str, (50, y + 12), 0.38, yolo_color)
        draw_mini_bar(panel, 130, y + 3, 60, 8, min(detect_ms, 100), 100,
                      yolo_color)
        y += 18

        # Row 3: VLM queue & latency
        put_text_shadow(panel, "VLM", (10, y + 12), 0.35, C["text_dim"])
        q_color = C["analyzing"] if vlm_queued > 0 else C["text_secondary"]
        put_text_shadow(panel, f"Q:{vlm_queued}", (50, y + 12), 0.38, q_color)
        put_text_shadow(panel, f"~{vlm_latency_ms:.0f}ms",
                        (110, y + 12), 0.38, C["text_secondary"])
        y += 18

        # Row 4: Success rate and P95 latency (compact)
        put_text_shadow(panel, "STATS", (10, y + 12), 0.35, C["text_dim"])
        sr_color = C["health_good"] if success_rate >= 0.9 else (
            C["health_warn"] if success_rate >= 0.7 else C["health_bad"]
        )
        put_text_shadow(panel, f"{success_rate:.0%} OK",
                        (55, y + 12), 0.35, sr_color)
        put_text_shadow(panel, f"P95:{p95_latency_ms:.0f}ms",
                        (130, y + 12), 0.35, C["text_dim"])
        y += 18

        # Playback speed (research mode)
        if research_mode and is_file_source:
            put_text_shadow(panel, "SPEED", (10, y + 12), 0.35, C["text_dim"])
            speed_str = f"{playback_speed}×"
            speed_color = C["speed_badge"] if playback_speed != 1.0 else C["text_secondary"]
            put_text_shadow(panel, speed_str, (60, y + 12), 0.38, speed_color)
            y += 18

        y += 4
        cv2.line(panel, (6, y), (pw - 6, y), C["line"], 1)
        y += 8

        # ── VLM Results header ───────────────────────────────────────────────
        results_header = f"ANALYSIS RESULTS"
        put_text_shadow(panel, results_header, (10, y + 14), 0.42, C["accent"])
        count_text = f"{vlm_total}"
        (cw, _), _ = cv2.getTextSize(count_text, FONT, 0.42, 1)
        # Count badge
        badge_x = pw - cw - 20
        cv2.rectangle(panel, (badge_x - 4, y + 2), (badge_x + cw + 4, y + 18),
                      C["accent_bg"], -1)
        cv2.rectangle(panel, (badge_x - 4, y + 2), (badge_x + cw + 4, y + 18),
                      C["accent_dim"], 1)
        put_text_shadow(panel, count_text, (badge_x, y + 15), 0.42, C["accent"])
        y += 24

        with self._results_lock:
            results = list(self._results)

        if not results:
            # Empty state
            y += 20
            put_text_shadow(panel, "Waiting for detections...",
                            (14, y + 14), 0.38, C["text_dim"])
            # Animated dots
            dots = "." * (int(time.time() * 2) % 4)
            put_text_shadow(panel, dots, (180, y + 14), 0.38, C["accent_dim"])
        else:
            for det in results:
                y = self._draw_result_card(panel, det, y, pw)
                if y > self.display_height - 20:
                    # Scroll indicator
                    put_text_shadow(panel, "▼ more results",
                                    (pw // 2 - 40, self.display_height - 8),
                                    0.32, C["text_dim"])
                    break

        return panel

    def _draw_result_card(self, panel: np.ndarray, det: Detection,
                          y: int, pw: int) -> int:
        """Draw a single VLM result card with thumbnail in the panel."""
        if y > self.display_height - 80:
            return y

        result = det.vlm_result or {}
        color = get_severity_color(result)

        # ── Card layout calculation ──────────────────────────────────────────
        thumb_size = 52
        card_margin = 6
        card_x1, card_x2 = card_margin, pw - card_margin
        card_inner_left = card_x1 + 5 + thumb_size + 10  # After accent + thumb

        # Estimate card height — gather all content first
        desc = result.get("description", result.get("fault_type",
               result.get("entity_type", "")))
        desc_lines = wrap_text(str(desc), max_chars=28)[:4] if desc else []
        action = result.get("immediate_action",
                 result.get("recommended_action", ""))
        action_lines = wrap_text(str(action), max_chars=28)[:2] if action else []
        has_severity = False
        severity = ""
        for k in ("severity", "threat_level", "priority", "condition"):
            if result.get(k):
                severity = str(result[k]).upper()
                has_severity = True
                break

        # Check for VLM label correction
        vlm_corrected_label = result.get("identified_object", "").strip()
        yolo_original_label = result.get("yolo_original_label", "").strip()
        has_label_correction = bool(vlm_corrected_label and yolo_original_label)

        # Calculate total card height
        content_h = 28  # Title row + confidence bar
        if has_label_correction:
            content_h += 20  # Label correction row
        if has_severity:
            content_h += 22
        content_h += len(desc_lines) * 18  # Description lines
        if action_lines:
            content_h += len(action_lines) * 18  # Action lines
        content_h += 10  # Bottom padding

        card_h = max(thumb_size + 14, content_h)
        card_y2 = min(y + card_h, self.display_height - 8)

        # ── Card background ──────────────────────────────────────────────────
        cv2.rectangle(panel, (card_x1, y), (card_x2, card_y2), C["card"], -1)

        # Left accent stripe (gradient)
        stripe_w = 4
        for sy in range(y, card_y2):
            t = (sy - y) / max(1, card_y2 - y - 1)
            sc = _blend_color(color, _blend_color(color, C["black"], 0.5), t)
            cv2.line(panel, (card_x1, sy), (card_x1 + stripe_w, sy), sc, 1)

        # ── Thumbnail ────────────────────────────────────────────────────────
        thumb_x = card_x1 + stripe_w + 2
        thumb_y = y + 4
        if det.crop is not None and det.crop.size > 0:
            try:
                thumb = cv2.resize(det.crop, (thumb_size, thumb_size))
                # Fit into panel (bounds check)
                t_y2 = min(thumb_y + thumb_size, panel.shape[0])
                t_x2 = min(thumb_x + thumb_size, panel.shape[1])
                t_h = t_y2 - thumb_y
                t_w = t_x2 - thumb_x
                if t_h > 0 and t_w > 0:
                    panel[thumb_y:t_y2, thumb_x:t_x2] = thumb[:t_h, :t_w]
                    # Thumbnail border
                    cv2.rectangle(panel, (thumb_x - 1, thumb_y - 1),
                                  (t_x2, t_y2), color, 1)
            except Exception:
                pass  # Skip thumbnail on error
        else:
            # Placeholder
            cv2.rectangle(panel, (thumb_x, thumb_y),
                          (thumb_x + thumb_size, thumb_y + thumb_size),
                          C["line"], -1)
            cv2.putText(panel, "?", (thumb_x + 17, thumb_y + 34), FONT, 0.8,
                        C["text_dim"], 1, cv2.LINE_AA)

        # ── Title row ────────────────────────────────────────────────────────
        cy = y + 16

        # Show VLM-corrected label or YOLO label
        if has_label_correction:
            display_label = vlm_corrected_label.upper()
        else:
            display_label = det.label.upper()

        put_text_shadow(panel, display_label, (card_inner_left, cy), 0.48, color)

        # Confidence + relative time on same row (right-aligned)
        time_text = _relative_time(det.timestamp)
        (ttw, _), _ = cv2.getTextSize(time_text, FONT, 0.36, 1)
        put_text_shadow(panel, time_text, (card_x2 - ttw - 6, cy), 0.36,
                        C["text_dim"])

        # Confidence bar (small)
        conf_bar_x = card_inner_left
        conf_bar_y = cy + 5
        conf = f"{det.confidence:.0%}"
        draw_mini_bar(panel, conf_bar_x, conf_bar_y, 55, 5,
                      det.confidence, 1.0, color)
        put_text_shadow(panel, conf, (conf_bar_x + 60, conf_bar_y + 6), 0.34,
                        C["text_secondary"])

        cy += 22

        # ── Label correction indicator ───────────────────────────────────────
        if has_label_correction:
            correction_text = f"YOLO: {yolo_original_label.upper()}"
            put_text_shadow(panel, correction_text, (card_inner_left, cy),
                            0.34, C["text_dim"])
            # Draw a strikethrough line through the old label
            (cw, ch), _ = cv2.getTextSize(correction_text, FONT, 0.34, 1)
            strike_y = cy - ch // 2
            cv2.line(panel, (card_inner_left, strike_y),
                     (card_inner_left + cw, strike_y), C["text_dim"], 1)
            # Arrow + corrected label
            put_text_shadow(panel, f"-> {vlm_corrected_label.upper()}",
                            (card_inner_left + cw + 4, cy), 0.34, C["accent"])
            cy += 18

        # ── Severity/status badge ────────────────────────────────────────────
        if has_severity:
            (sw, sh), _ = cv2.getTextSize(severity, FONT, 0.38, 1)
            badge_x1 = card_inner_left
            badge_y1 = cy - 1
            badge_x2 = badge_x1 + sw + 12
            badge_y2 = cy + sh + 6

            # Badge with gradient fill
            draw_gradient_rect(panel, badge_x1, badge_y1, badge_x2, badge_y2,
                               color, _blend_color(color, C["black"], 0.4))
            cv2.putText(panel, severity, (badge_x1 + 6, badge_y2 - 4), FONT,
                        0.38, C["black"], 1, cv2.LINE_AA)
            cy += sh + 14

        # ── Description lines ────────────────────────────────────────────────
        for line in desc_lines:
            if cy > card_y2 - 16:
                break
            put_text_shadow(panel, line, (card_inner_left, cy + 12), 0.38,
                            C["text_secondary"])
            cy += 18

        # ── Action (if present) ──────────────────────────────────────────────
        if action_lines and cy < card_y2 - 16:
            for i, aline in enumerate(action_lines):
                if cy > card_y2 - 16:
                    break
                prefix = "-> " if i == 0 else "   "
                put_text_shadow(panel, f"{prefix}{aline}",
                                (card_inner_left, cy + 12), 0.36, C["medium"])
                cy += 18

        # ── Bottom border ────────────────────────────────────────────────────
        cv2.line(panel, (card_x1 + stripe_w, card_y2),
                 (card_x2, card_y2), C["line"], 1)
        return card_y2 + 5

    # ─────────────────────────────────────────────────────────────────────────
    # Window management
    # ─────────────────────────────────────────────────────────────────────────

    def show(self, frame: np.ndarray) -> int:
        """Show frame in window. Returns key pressed (or -1)."""
        if self.video_writer:
            self.video_writer.write(frame)
            
        if not hasattr(self, "_window_created"):
            cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_title, self.display_width,
                             self.display_height)
            self._window_created = True
        cv2.imshow(self.window_title, frame)
        return cv2.waitKey(1)

    def close(self):
        cv2.destroyAllWindows()
        if hasattr(self, 'video_writer') and self.video_writer:
            self.video_writer.release()
