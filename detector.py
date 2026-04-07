"""
YOLO-World Detection Engine
============================
Runs YOLO-World open-vocabulary detection on drone frames.
Filters detections by confidence and forwards interesting crops to the VLM queue.

Enhancements:
  • Temporal smoothing — detections must appear in N consecutive frames to be promoted
  • Cross-class NMS — merges overlapping boxes of semantically similar classes
  • Tracking IDs — assigns persistent IDs to stable detections across frames
"""

import cv2
import numpy as np
import time
import logging
import threading
from typing import List, Tuple, Optional, Callable, Dict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single detection from YOLO-World."""
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    label: str
    confidence: float
    frame_id: int
    timestamp: float
    crop: Optional[np.ndarray] = None
    vlm_status: str = "pending"        # pending | queued | analyzing | done | skipped
    vlm_result: Optional[dict] = None
    track_id: int = -1                 # Persistent tracking ID (-1 = unassigned)
    stable: bool = False               # True if seen in N+ consecutive frames
    consecutive_frames: int = 1        # How many consecutive frames this has appeared

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


def compute_iou(boxA: Tuple, boxB: Tuple) -> float:
    """Compute Intersection over Union of two bboxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou


# ─────────────────────────────────────────────────────────────────────────────
# Semantic class groups for cross-class NMS
# ─────────────────────────────────────────────────────────────────────────────

SEMANTIC_GROUPS = {
    "person":    {"person", "soldier", "armed person", "poacher", "waving person",
                  "injured person", "swimmer"},
    "vehicle":   {"vehicle", "car", "truck", "military vehicle"},
    "aircraft":  {"aircraft"},
    "fire":      {"fire", "signal fire", "campfire"},
    "damage":    {"damage", "structural damage", "crack", "fracture", "deformation", "hole"},
    "animal":    {"elephant", "rhino", "lion", "tiger", "leopard", "giraffe",
                  "buffalo", "zebra", "animal"},
}

def _get_semantic_group(label: str) -> Optional[str]:
    """Return the semantic group key for a label, or None."""
    label_lower = label.lower()
    for group, members in SEMANTIC_GROUPS.items():
        if label_lower in members:
            return group
    return None


class AnalysisRegistry:
    """
    Tracks which detected objects have been analyzed by the VLM.
    Uses persistent track_ids from the TemporalTracker.

    Key behaviours:
      • Every unique track_id is analyzed exactly once on first appearance
      • Re-analysis triggers ONLY when the bounding box area grows
        significantly (object came closer / into clearer view)
      • Objects that leave the scene get expired; if they reappear they
        receive a new track_id and are treated as fresh
    """

    # Status constants
    PENDING   = "pending"
    QUEUED    = "queued"
    ANALYZING = "analyzing"
    DONE      = "done"

    def __init__(self, area_growth_threshold: float = 0.5,
                 expire_after_frames: int = 15):
        """
        Args:
            area_growth_threshold: fractional increase in bbox area required
                                   to trigger re-analysis (0.5 = 50% larger).
            expire_after_frames:   remove registry entry after the track has
                                   been absent for this many frames.
        """
        self.area_growth_threshold = area_growth_threshold
        self.expire_after_frames = expire_after_frames

        # track_id → {status, bbox_area, last_frame_id, result}
        self._registry: Dict[int, dict] = {}
        self._lock = threading.Lock()

    # ─── Query ────────────────────────────────────────────────────────────

    def should_analyze(self, detection) -> bool:
        """
        Decide whether *detection* should be sent to the VLM queue.

        Rules:
          1. track_id not in registry           → YES (new object)
          2. status is QUEUED or ANALYZING      → NO  (already in pipeline)
          3. status is DONE and area grew 50%+  → YES (re-analyze)
          4. status is DONE, no big change      → NO  (skip)
        """
        tid = detection.track_id
        if tid < 0:
            return False  # untracked — shouldn't happen, but guard

        area = detection.area

        with self._lock:
            entry = self._registry.get(tid)

            if entry is None:
                # Rule 1 — brand-new object
                return True

            if entry["status"] in (self.QUEUED, self.ANALYZING):
                # Rule 2 — already in the pipeline
                return False

            if entry["status"] == self.DONE:
                prev_area = entry.get("bbox_area", 0)
                if prev_area > 0 and area > prev_area * (1.0 + self.area_growth_threshold):
                    # Rule 3 — significantly clearer view
                    logger.info(
                        f"Track {tid} area grew {prev_area}→{area} "
                        f"(+{((area / prev_area) - 1) * 100:.0f}%) — re-queuing"
                    )
                    return True
                # Rule 4 — no big change
                return False

        return False

    # ─── Status transitions ───────────────────────────────────────────────

    def mark_queued(self, track_id: int, bbox_area: int = 0, frame_id: int = 0):
        with self._lock:
            self._registry[track_id] = {
                "status": self.QUEUED,
                "bbox_area": bbox_area,
                "last_frame_id": frame_id,
                "result": None,
            }

    def mark_analyzing(self, track_id: int):
        with self._lock:
            entry = self._registry.get(track_id)
            if entry:
                entry["status"] = self.ANALYZING

    def mark_done(self, track_id: int, bbox_area: int, result: dict):
        with self._lock:
            self._registry[track_id] = {
                "status": self.DONE,
                "bbox_area": bbox_area,
                "last_frame_id": self._registry.get(track_id, {}).get("last_frame_id", 0),
                "result": result,
            }

    # ─── Maintenance ──────────────────────────────────────────────────────

    def update_frame(self, active_track_ids: set, current_frame_id: int):
        """
        Call once per detection cycle.  Updates last_frame_id for active
        tracks and expires entries whose tracks have vanished.
        """
        with self._lock:
            # Update active tracks
            for tid in active_track_ids:
                if tid in self._registry:
                    self._registry[tid]["last_frame_id"] = current_frame_id

            # Expire stale entries
            to_remove = []
            for tid, entry in self._registry.items():
                if tid not in active_track_ids:
                    frames_absent = current_frame_id - entry.get("last_frame_id", 0)
                    if frames_absent > self.expire_after_frames:
                        to_remove.append(tid)
            for tid in to_remove:
                del self._registry[tid]

    def clear(self):
        with self._lock:
            self._registry.clear()

    @property
    def stats(self) -> Dict[str, int]:
        """Return counts by status for display / debugging."""
        with self._lock:
            counts: Dict[str, int] = {}
            for entry in self._registry.values():
                s = entry["status"]
                counts[s] = counts.get(s, 0) + 1
            return counts


# ─────────────────────────────────────────────────────────────────────────────
# Temporal stability tracker
# ─────────────────────────────────────────────────────────────────────────────

class TemporalTracker:
    """
    Tracks detections across frames to assign persistent IDs and determine
    stability (appeared in N+ consecutive frames).

    Uses centroid + IoU matching between frames. Simple and lightweight —
    no Kalman filter or deep features needed for drone feeds.
    """

    def __init__(self, iou_threshold: float = 0.4, min_frames: int = 2,
                 max_disappeared: int = 5):
        self.iou_threshold = iou_threshold
        self.min_frames = min_frames
        self.max_disappeared = max_disappeared

        self._next_id = 1
        # Tracked objects: {track_id: {"bbox", "label", "consecutive", "disappeared", "frame_id"}}
        self._tracked: Dict[int, dict] = {}

    def update(self, detections: List[Detection], frame_id: int) -> List[Detection]:
        """
        Match current detections to tracked objects, assign IDs,
        and mark stable detections.
        """
        if not detections:
            # Increment disappeared count for all tracked
            to_remove = []
            for tid, obj in self._tracked.items():
                obj["disappeared"] += 1
                if obj["disappeared"] > self.max_disappeared:
                    to_remove.append(tid)
            for tid in to_remove:
                del self._tracked[tid]
            return detections

        if not self._tracked:
            # First frame — register all
            for det in detections:
                det.track_id = self._next_id
                det.consecutive_frames = 1
                det.stable = (1 >= self.min_frames)
                self._tracked[self._next_id] = {
                    "bbox": det.bbox,
                    "label": det.label,
                    "consecutive": 1,
                    "disappeared": 0,
                    "frame_id": frame_id,
                }
                self._next_id += 1
            return detections

        # ── Match detections to existing tracks ──────────────────────────────
        tracked_ids = list(self._tracked.keys())
        matched_det = set()
        matched_track = set()

        # Build IoU matrix
        iou_pairs = []
        for di, det in enumerate(detections):
            for ti, tid in enumerate(tracked_ids):
                obj = self._tracked[tid]
                # Only match same label or same semantic group
                if det.label == obj["label"] or \
                   (_get_semantic_group(det.label) is not None and
                    _get_semantic_group(det.label) == _get_semantic_group(obj["label"])):
                    iou = compute_iou(det.bbox, obj["bbox"])
                    if iou > self.iou_threshold:
                        iou_pairs.append((iou, di, tid))

        # Greedy matching — highest IoU first
        iou_pairs.sort(reverse=True)
        for iou, di, tid in iou_pairs:
            if di in matched_det or tid in matched_track:
                continue
            matched_det.add(di)
            matched_track.add(tid)

            obj = self._tracked[tid]
            obj["bbox"] = detections[di].bbox
            obj["label"] = detections[di].label
            obj["consecutive"] += 1
            obj["disappeared"] = 0
            obj["frame_id"] = frame_id

            detections[di].track_id = tid
            detections[di].consecutive_frames = obj["consecutive"]
            detections[di].stable = (obj["consecutive"] >= self.min_frames)

        # ── Register unmatched detections as new tracks ──────────────────────
        for di in range(len(detections)):
            if di not in matched_det:
                tid = self._next_id
                self._next_id += 1
                detections[di].track_id = tid
                detections[di].consecutive_frames = 1
                detections[di].stable = (1 >= self.min_frames)
                self._tracked[tid] = {
                    "bbox": detections[di].bbox,
                    "label": detections[di].label,
                    "consecutive": 1,
                    "disappeared": 0,
                    "frame_id": frame_id,
                }

        # ── Increment disappeared for unmatched tracks ───────────────────────
        to_remove = []
        for tid in tracked_ids:
            if tid not in matched_track:
                self._tracked[tid]["disappeared"] += 1
                if self._tracked[tid]["disappeared"] > self.max_disappeared:
                    to_remove.append(tid)
        for tid in to_remove:
            del self._tracked[tid]

        return detections

    def clear(self):
        self._tracked.clear()
        self._next_id = 1


def cross_class_nms(detections: List[Detection], iou_threshold: float = 0.5) -> List[Detection]:
    """
    Merge overlapping detections that belong to the same semantic group.
    Keeps the highest-confidence detection when two boxes overlap significantly.
    """
    if len(detections) <= 1:
        return detections

    # Sort by confidence descending
    dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    keep = []
    suppressed = set()

    for i, det_i in enumerate(dets):
        if i in suppressed:
            continue
        keep.append(det_i)
        group_i = _get_semantic_group(det_i.label)

        for j in range(i + 1, len(dets)):
            if j in suppressed:
                continue
            det_j = dets[j]
            group_j = _get_semantic_group(det_j.label)

            # Only suppress if same semantic group
            if group_i is not None and group_i == group_j:
                if compute_iou(det_i.bbox, det_j.bbox) > iou_threshold:
                    suppressed.add(j)

    return keep


class YOLOWorldDetector:
    """
    YOLO-World detector that runs on frames and produces Detection objects.
    Includes temporal smoothing and cross-class NMS.
    """

    def __init__(self, model_name: str, classes: List[str], device: str = "auto",
                 conf_threshold: float = 0.05, iou_threshold: float = 0.45,
                 imgsz: int = 640, crop_padding: float = 0.15,
                 min_bbox_area: int = 1500,
                 temporal_smoothing: bool = True,
                 stability_min_frames: int = 2,
                 stability_iou_threshold: float = 0.4,
                 enable_cross_class_nms: bool = True):

        self.model_name = model_name
        self.classes = classes
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.crop_padding = crop_padding
        self.min_bbox_area = min_bbox_area
        self.temporal_smoothing = temporal_smoothing
        self.enable_cross_class_nms = enable_cross_class_nms

        self._model = None
        self._model_lock = threading.Lock()

        # Temporal tracker
        self._tracker = TemporalTracker(
            iou_threshold=stability_iou_threshold,
            min_frames=stability_min_frames,
        ) if temporal_smoothing else None

        # Stats
        self.inference_time_ms: float = 0.0
        self.last_detection_count: int = 0

    def load(self) -> bool:
        """
        Load YOLO-World with fp16 inference and optional torch.compile.
        Optimised for RTX 4060 Laptop (8 GB VRAM, Ampere architecture).
        """
        try:
            from ultralytics import YOLOWorld
            import torch

            logger.info(f"Loading YOLO-World: {self.model_name}")

            # ── Resolve device ────────────────────────────────────────────────
            if self.device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                    name = torch.cuda.get_device_name(0)
                    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    logger.info(f"CUDA device: {name}  ({vram:.1f} GB VRAM)")
                else:
                    device = "cpu"
                    logger.warning("No CUDA GPU — YOLO will run slowly on CPU")
            else:
                device = self.device

            self._device = device

            # ── Load weights ──────────────────────────────────────────────────
            self._model = YOLOWorld(f"{self.model_name}.pt")
            self._model.set_classes(self.classes)

            # ── fp16 on GPU: halves VRAM, ~1.3x faster on Ampere ─────────────
            self._use_half = (device == "cuda")
            if self._use_half:
                logger.info("fp16 inference enabled")

            self._compiled = False

            # ── Warmup: 3 passes (kernel init + compile graph capture) ────────
            logger.info("Warming up YOLO-World…")
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            for _ in range(3):
                self._model.predict(
                    dummy,
                    device=device,
                    half=self._use_half,
                    verbose=False,
                )

            if device == "cuda":
                used_mb = torch.cuda.memory_allocated() / 1024**2
                logger.info(f"YOLO VRAM after load: {used_mb:.0f} MB")

            logger.info(
                f"✓ YOLO-World ready  model={self.model_name}  "
                f"device={device}  fp16={self._use_half}  compiled={self._compiled}"
            )
            logger.info(
                f"  Classes ({len(self.classes)}): "
                f"{', '.join(self.classes[:6])}"
                f"{'…' if len(self.classes) > 6 else ''}"
            )
            return True

        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            return False
        except Exception as exc:
            logger.error(f"Failed to load YOLO-World: {exc}", exc_info=True)
            return False

    def update_classes(self, new_classes: List[str]):
        """Hot-swap detection classes without reloading the model."""
        with self._model_lock:
            self.classes = new_classes
            if self._model:
                self._model.set_classes(new_classes)
            logger.info(f"Updated classes: {new_classes}")
        # Clear tracker on class change
        if self._tracker:
            self._tracker.clear()

    def detect(self, frame: np.ndarray, frame_id: int) -> List[Detection]:
        """
        Run detection on a single frame.
        Returns list of Detection objects with cropped images.
        """
        if self._model is None:
            return []

        h, w = frame.shape[:2]
        t0 = time.time()

        with self._model_lock:
            results = self._model.predict(
                frame,
                device=self._device,
                half=getattr(self, "_use_half", False),  # fp16
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                verbose=False,
                max_det=50,
            )

        self.inference_time_ms = (time.time() - t0) * 1000

        detections = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_idx = int(box.cls[0])

                # Clamp to frame
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(x1 + 1, min(x2, w))
                y2 = max(y1 + 1, min(y2, h))

                area = (x2 - x1) * (y2 - y1)
                if area < self.min_bbox_area:
                    continue

                label = self.classes[cls_idx] if cls_idx < len(self.classes) else f"class_{cls_idx}"

                # Extract crop with padding
                pad_x = int((x2 - x1) * self.crop_padding)
                pad_y = int((y2 - y1) * self.crop_padding)
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(w, x2 + pad_x)
                cy2 = min(h, y2 + pad_y)
                crop = frame[cy1:cy2, cx1:cx2].copy()

                det = Detection(
                    bbox=(x1, y1, x2, y2),
                    label=label,
                    confidence=conf,
                    frame_id=frame_id,
                    timestamp=time.time(),
                    crop=crop
                )
                detections.append(det)

        # ── Cross-class NMS ──────────────────────────────────────────────────
        if self.enable_cross_class_nms and len(detections) > 1:
            detections = cross_class_nms(detections, iou_threshold=self.iou_threshold)

        # ── Temporal tracking ────────────────────────────────────────────────
        if self._tracker:
            detections = self._tracker.update(detections, frame_id)

        self.last_detection_count = len(detections)
        return detections

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
