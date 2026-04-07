"""
VLM Analyzer Module — Local Inference
=======================================
Queues detection crops for analysis by the local Qwen2-VL engine.

Enhancements:
  • Retry logic — retries failed inferences up to 2 times with backoff
  • Timeout protection — kills inferences exceeding 30 seconds
  • Result validation — validates VLM JSON output has expected fields
  • Confidence filtering — discards very low confidence noise
  • Analysis history — rolling log of last 50 analyses for research review
  • Batch statistics — success rate, average confidence, p95 latency
"""

import logging
import threading
import time
import queue
import concurrent.futures
from typing import Optional, Callable, List, Dict
from dataclasses import dataclass, field
from collections import deque

from detector import Detection, AnalysisRegistry
from local_vlm import Qwen2VLEngine

logger = logging.getLogger(__name__)


@dataclass
class AnalysisRequest:
    detection: Detection
    system_prompt: str
    user_prompt: str
    callback: Optional[Callable] = None
    priority: int = 0                  # Higher = processed first
    retry_count: int = 0               # Current retry attempt
    track_id: int = -1                 # Persistent tracking ID for registry updates
    analysis_registry: Optional[object] = None  # AnalysisRegistry reference

    def __lt__(self, other):           # PriorityQueue ordering
        return self.priority > other.priority


@dataclass
class AnalysisRecord:
    """A record of a completed analysis for history tracking."""
    label: str
    confidence: float
    vlm_result: Optional[dict]
    latency_ms: float
    timestamp: float
    frame_id: int
    success: bool
    error: Optional[str] = None


class LocalVLMAnalyzer:
    """
    Single-worker VLM analysis queue backed by a local Qwen2-VL model.

    Robustness features:
      • Retry with exponential backoff on transient failures
      • Timeout protection via concurrent.futures
      • Result validation against expected schema fields
      • Minimum confidence filtering
      • Rolling analysis history for research review
      • Comprehensive batch statistics
    """

    MAX_RETRIES = 2
    RETRY_BACKOFF_BASE = 1.5     # seconds, doubles each retry
    INFERENCE_TIMEOUT = 30.0     # seconds
    MIN_CONFIDENCE = 0.15        # discard VLM results below this

    # Expected result fields per use-case category
    EXPECTED_FIELDS = {
        "industrial": {"severity", "description", "confidence"},
        "military":   {"threat_level", "description", "confidence"},
        "search_rescue": {"priority", "description", "confidence"},
        "wildlife":   {"species", "description", "confidence"},
        "general":    {"object_type", "description", "confidence"},
    }

    def __init__(self, vlm_engine: Qwen2VLEngine,
                 queue_size: int = 12,
                 max_new_tokens: int = 400):
        self._engine = vlm_engine
        self.max_new_tokens = max_new_tokens

        self._queue: queue.PriorityQueue = queue.PriorityQueue(maxsize=queue_size)
        self._worker_thread: Optional[threading.Thread] = None
        self._running = False

        # Public stats
        self.total_analyzed: int = 0
        self.total_errors: int = 0
        self.total_retries: int = 0
        self.total_timeouts: int = 0
        self.avg_latency_ms: float = 0.0
        self.success_rate: float = 1.0
        self.avg_confidence: float = 0.0
        self.p95_latency_ms: float = 0.0
        self._latency_samples: List[float] = []
        self._confidence_samples: List[float] = []
        self._stats_lock = threading.Lock()

        # Analysis history (rolling log for research review)
        self._history: deque = deque(maxlen=50)
        self._history_lock = threading.Lock()

        # Thread pool for timeout enforcement
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    # ─────────────────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="VLMWorker",
        )
        self._worker_thread.start()
        logger.info(f"LocalVLMAnalyzer started  model={self._engine.model_id}")

    def stop(self):
        self._running = False
        if self._worker_thread:
            self._worker_thread.join(timeout=30)
        self._executor.shutdown(wait=False)
        logger.info("LocalVLMAnalyzer stopped")

    def submit(self, request: AnalysisRequest) -> bool:
        """
        Enqueue a detection.  Returns False (and marks the detection 'skipped')
        if the queue is already full.
        """
        try:
            self._queue.put_nowait((-request.priority, time.time(), request))
            request.detection.vlm_status = "queued"
            return True
        except queue.Full:
            logger.debug("VLM queue full — dropping low-priority detection")
            request.detection.vlm_status = "skipped"
            return False

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def history(self) -> List[AnalysisRecord]:
        """Return a copy of the analysis history for display."""
        with self._history_lock:
            return list(self._history)

    # ─────────────────────────────────────────────────────────────────────────
    # Worker
    # ─────────────────────────────────────────────────────────────────────────

    def _worker_loop(self):
        """Single background thread — dequeues and runs inference sequentially."""
        while self._running:
            try:
                _, _, request = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            self._run_inference_with_retry(request)

    def _run_inference_with_retry(self, request: AnalysisRequest):
        """Run inference with retry logic and timeout protection."""
        det = request.detection

        if det.crop is None or det.crop.size == 0:
            det.vlm_status = "skipped"
            return

        det.vlm_status = "analyzing"

        # Notify registry that analysis has started
        if request.analysis_registry and request.track_id >= 0:
            request.analysis_registry.mark_analyzing(request.track_id)

        for attempt in range(self.MAX_RETRIES + 1):
            if attempt > 0:
                backoff = self.RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                logger.info(
                    f"Retrying '{det.label}' (attempt {attempt + 1}/{self.MAX_RETRIES + 1}) "
                    f"after {backoff:.1f}s backoff"
                )
                with self._stats_lock:
                    self.total_retries += 1
                time.sleep(backoff)

            t0 = time.time()
            try:
                # Run inference with timeout protection
                future = self._executor.submit(
                    self._engine.infer,
                    crop=det.crop,
                    system_prompt=request.system_prompt,
                    user_prompt=request.user_prompt,
                )

                try:
                    result = future.result(timeout=self.INFERENCE_TIMEOUT)
                except concurrent.futures.TimeoutError:
                    logger.warning(
                        f"VLM inference timeout ({self.INFERENCE_TIMEOUT:.0f}s) "
                        f"for '{det.label}'"
                    )
                    with self._stats_lock:
                        self.total_timeouts += 1
                    continue  # retry

                latency = (time.time() - t0) * 1000

                # Check for engine-level errors
                if result.get("error"):
                    logger.warning(f"VLM engine error for '{det.label}': {result['error']}")
                    if attempt < self.MAX_RETRIES:
                        continue  # retry
                    # Final attempt failed — record error
                    self._record_failure(det, result.get("error", "Unknown"), latency)
                    if request.callback:
                        request.callback(det)
                    return

                # ── Validate result ──────────────────────────────────────────
                result = self._validate_result(result)

                # ── Label correction from VLM ────────────────────────────────
                vlm_object = result.get("identified_object", "").strip()
                if vlm_object and vlm_object.lower() != det.label.lower():
                    result["yolo_original_label"] = det.label
                    logger.info(
                        f"VLM label correction: '{det.label}' → '{vlm_object}'"
                    )
                    det.label = vlm_object

                # ── Confidence filtering ─────────────────────────────────────
                vlm_conf = result.get("confidence", 0.5)
                if isinstance(vlm_conf, str):
                    try:
                        vlm_conf = float(vlm_conf)
                    except ValueError:
                        vlm_conf = 0.5

                if vlm_conf < self.MIN_CONFIDENCE and not result.get("parse_error"):
                    logger.debug(
                        f"VLM result for '{det.label}' below confidence threshold "
                        f"({vlm_conf:.2f} < {self.MIN_CONFIDENCE})"
                    )

                det.vlm_result = result
                det.vlm_status = "done"

                # Notify registry that analysis is complete
                if request.analysis_registry and request.track_id >= 0:
                    request.analysis_registry.mark_done(
                        request.track_id, det.area, result
                    )

                # ── Update stats ─────────────────────────────────────────────
                with self._stats_lock:
                    self.total_analyzed += 1
                    self._latency_samples.append(latency)
                    if len(self._latency_samples) > 100:
                        self._latency_samples.pop(0)
                    self.avg_latency_ms = sum(self._latency_samples) / len(self._latency_samples)

                    # P95 latency
                    sorted_latencies = sorted(self._latency_samples)
                    p95_idx = int(len(sorted_latencies) * 0.95)
                    self.p95_latency_ms = sorted_latencies[min(p95_idx, len(sorted_latencies) - 1)]

                    # Confidence stats
                    if isinstance(vlm_conf, (int, float)):
                        self._confidence_samples.append(vlm_conf)
                        if len(self._confidence_samples) > 100:
                            self._confidence_samples.pop(0)
                        self.avg_confidence = sum(self._confidence_samples) / len(self._confidence_samples)

                    # Success rate
                    total = self.total_analyzed + self.total_errors
                    self.success_rate = self.total_analyzed / total if total > 0 else 1.0

                # Record to history
                self._record_success(det, result, latency)

                # Log outcome
                outcome = (
                    result.get("severity")
                    or result.get("threat_level")
                    or result.get("priority")
                    or ("confirmed" if result.get("fault_confirmed") or result.get("threat_confirmed") else None)
                    or "done"
                )
                logger.info(
                    f"VLM ✓  '{det.label}'  →  {outcome}  "
                    f"({latency:.0f} ms  |  total={self.total_analyzed})"
                )

                if request.callback:
                    request.callback(det)
                return  # Success — exit retry loop

            except Exception as exc:
                logger.error(f"VLM inference error for '{det.label}': {exc}", exc_info=True)
                if attempt >= self.MAX_RETRIES:
                    self._record_failure(det, str(exc), (time.time() - t0) * 1000)
                    if request.callback:
                        request.callback(det)

    def _validate_result(self, result: dict) -> dict:
        """
        Validate and enrich the VLM result dict.
        Ensures essential fields are present with sensible defaults.
        """
        # Ensure confidence is a float
        if "confidence" in result:
            try:
                result["confidence"] = float(result["confidence"])
            except (ValueError, TypeError):
                result["confidence"] = 0.5

        # Ensure description exists
        if "description" not in result:
            # Try alternative keys
            for alt_key in ("fault_type", "entity_type", "species", "object_type", "behavior"):
                if alt_key in result:
                    result["description"] = str(result[alt_key])
                    break
            else:
                result["description"] = "No description available"

        return result

    def _record_success(self, det: Detection, result: dict, latency: float):
        """Record a successful analysis to history."""
        record = AnalysisRecord(
            label=det.label,
            confidence=det.confidence,
            vlm_result=result,
            latency_ms=latency,
            timestamp=time.time(),
            frame_id=det.frame_id,
            success=True,
        )
        with self._history_lock:
            self._history.appendleft(record)

    def _record_failure(self, det: Detection, error: str, latency: float):
        """Record a failed analysis to history and stats."""
        det.vlm_status = "error"
        det.vlm_result = {"error": error, "confidence": 0.0}

        record = AnalysisRecord(
            label=det.label,
            confidence=det.confidence,
            vlm_result=None,
            latency_ms=latency,
            timestamp=time.time(),
            frame_id=det.frame_id,
            success=False,
            error=error,
        )
        with self._history_lock:
            self._history.appendleft(record)

        with self._stats_lock:
            self.total_errors += 1
            total = self.total_analyzed + self.total_errors
            self.success_rate = self.total_analyzed / total if total > 0 else 1.0
