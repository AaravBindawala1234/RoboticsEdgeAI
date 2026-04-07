"""
Drone Feed Analysis System - Main Entry Point
==============================================
Orchestrates video capture → YOLO-World detection → Local Qwen2-VL analysis → display

Usage:
    python main.py                          # Run with config.py settings
    python main.py --use-case military      # Override use case
    python main.py --source 1              # Use camera index 1
    python main.py --source video.mp4      # Use video file
    python main.py --research              # Enable research mode (with video file)
    python main.py --discover              # Discover available cameras
    python main.py --list-modes            # List available use cases
    python main.py --no-vlm               # Detection only (faster, no VLM)
    python main.py --vram-check           # Report GPU VRAM and exit
"""

# ── Fix NVIDIA library paths for bitsandbytes / CUDA ─────────────────────────
import os, sys, pathlib, ctypes
_venv_nvidia_lib = pathlib.Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia" / "cu13" / "lib"
if _venv_nvidia_lib.exists():
    # Set LD_LIBRARY_PATH for any child processes
    _ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if str(_venv_nvidia_lib) not in _ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{_venv_nvidia_lib}:{_ld_path}" if _ld_path else str(_venv_nvidia_lib)
    # Preload critical NVIDIA .so files so they're available to bitsandbytes
    for _lib_name in ("libnvJitLink.so.13", "libnvrtc.so"):
        _lib_path = _venv_nvidia_lib / _lib_name
        if _lib_path.exists():
            try:
                ctypes.cdll.LoadLibrary(str(_lib_path))
            except OSError:
                pass
# ──────────────────────────────────────────────────────────────────────────────

import cv2
import time
import logging
import argparse
import sys
import os
import signal
import threading
from typing import Optional, List, Tuple, Dict

# ── Configure logging before any imports ──────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)-18s  %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("main")

# ── Project imports ────────────────────────────────────────────────────────────
from config import config, USE_CASES
from capture import create_capture, discover_cameras
from detector import YOLOWorldDetector, AnalysisRegistry
from analyzer import LocalVLMAnalyzer, AnalysisRequest
from local_vlm import Qwen2VLEngine
from display import DisplayManager
from profiler import SystemProfiler


def parse_args():
    parser = argparse.ArgumentParser(description="Drone Feed Analysis System")
    parser.add_argument("--use-case", choices=list(USE_CASES.keys()),
                        help="Analysis mode (overrides config.py)")
    parser.add_argument("--source", help="Camera index or video file path")
    parser.add_argument("--yolo-model", help="YOLO-World model variant")
    parser.add_argument("--vlm-model", help="HuggingFace model ID for local VLM")
    parser.add_argument("--discover", action="store_true",
                        help="Discover available cameras and exit")
    parser.add_argument("--list-modes", action="store_true",
                        help="List available use cases and exit")
    parser.add_argument("--vram-check", action="store_true",
                        help="Print GPU VRAM info and exit")
    parser.add_argument("--no-vlm", action="store_true",
                        help="Detection only — skip VLM analysis")
    parser.add_argument("--no-display", action="store_true",
                        help="Headless mode (no OpenCV window)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile (faster startup, slower inference)")
    parser.add_argument("--research", action="store_true",
                        help="Enable research mode (video file playback with controls)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging")
    parser.add_argument("--profile", action="store_true",
                        help="Enable background system profiling (logs to CSV)")
    parser.add_argument("--record", metavar="PATH", type=str,
                        help="Record the display output to an MP4 file")
    return parser.parse_args()


def vram_check():
    """Print current GPU VRAM allocation and exit."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("No CUDA GPU detected.")
            return
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1024**3
        alloc = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"\nGPU: {name}")
        print(f"  Total VRAM  : {total:.2f} GB")
        print(f"  Allocated   : {alloc:.2f} GB")
        print(f"  Reserved    : {reserved:.2f} GB")
        print(f"  Free (est.) : {total - reserved:.2f} GB")
        print()
        print("Expected usage when running:")
        print(f"  Qwen2-VL-7B AWQ  : ~4.2 GB")
        print(f"  YOLOv8m fp16     : ~1.0 GB")
        print(f"  Peak activations : ~1.0 GB")
        print(f"  Overhead         : ~0.3 GB")
        print(f"  ─────────────────────────")
        print(f"  Total peak       : ~6.5 GB  ({'✓ fits' if total >= 7 else '⚠ tight'})")
    except ImportError:
        print("PyTorch not installed.")


def get_use_case_profile():
    if config.use_case not in USE_CASES:
        logger.error(f"Unknown use case '{config.use_case}'. Options: {list(USE_CASES.keys())}")
        sys.exit(1)
    return USE_CASES[config.use_case]


def print_startup_banner(use_case_name: str, profile: dict, use_vlm: bool,
                         research_mode: bool = False):
    print("\n" + "═" * 65)
    print("  DRONE FEED ANALYSIS SYSTEM  —  LOCAL INFERENCE")
    if research_mode:
        print("  ╔═══════════════════════════╗")
        print("  ║     RESEARCH MODE         ║")
        print("  ╚═══════════════════════════╝")
    print("═" * 65)
    print(f"  Use case   : {use_case_name.upper()} — {profile['description']}")
    if use_vlm:
        print(f"  VLM model  : {config.vlm_model_id}  (local GPU)")
    else:
        print(f"  VLM model  : disabled (detection only)")
    print(f"  YOLO model : {config.yolo_model}  (fp16)")
    print(f"  Video src  : {config.video_source}")
    print(f"  Classes    : {len(profile['yolo_classes'])} open-vocabulary classes")
    print("═" * 65)
    print("  Controls:")
    print("    Q / ESC   — Quit")
    print("    SPACE     — Pause / Resume")
    print("    C         — Clear results panel")
    print("    S         — Save snapshot")
    print("    +/-       — Adjust YOLO confidence")
    print("    1-5       — Switch use case live")
    print("    V         — Print VRAM stats")
    if research_mode:
        print("  ─── Research Mode ────────────────")
        print("    [ / ]     — Decrease / Increase playback speed")
        print("    ← / →     — Seek backward / forward 5 seconds")
        print("    L         — Toggle loop")
    print("═" * 65 + "\n")


class DroneAnalysisSystem:
    """Main system controller."""

    def __init__(self, use_vlm: bool = True, headless: bool = False,
                 use_compile: bool = True, research_mode: bool = False,
                 enable_profiling: bool = False, record_path: Optional[str] = None):
        self.use_vlm = use_vlm
        self.headless = headless
        self.research_mode = research_mode
        self.enable_profiling = enable_profiling
        self.record_path = record_path
        self._running = False
        self._paused = False

        self._latest_frame_data = None
        self._detect_lock = threading.Lock()
        self._yolo_thread = None

        self.profile = get_use_case_profile()

        # ── Video capture ────────────────────────────────────────────────────
        source = config.video_source
        if isinstance(source, str) and source.lower() != "realsense":
            try:
                source = int(source)
            except ValueError:
                pass  # keep as file path string

        self.capture = create_capture(
            source=source,
            width=config.capture_width,
            height=config.capture_height,
            target_fps=config.target_fps,
        )

        # Auto-enable research mode for file sources
        if self.capture.is_file_source and not research_mode:
            logger.info("File source detected — auto-enabling research mode indicators")
            self.research_mode = True

        # Disable looping if we are recording the file
        if self.record_path and hasattr(self.capture, 'loop'):
            self.capture.loop = False
            logger.info("Recording enabled — playback looping disabled")

        # ── YOLO-World ───────────────────────────────────────────────────────
        self.detector = YOLOWorldDetector(
            model_name=config.yolo_model,
            classes=self.profile["yolo_classes"],
            device=config.yolo_device,
            conf_threshold=config.yolo_conf,
            iou_threshold=config.yolo_iou,
            imgsz=config.yolo_imgsz,
            crop_padding=config.vlm_crop_padding,
            min_bbox_area=config.vlm_min_bbox_area,
            temporal_smoothing=config.temporal_smoothing,
            stability_min_frames=config.stability_min_frames,
            stability_iou_threshold=config.stability_iou_threshold,
            enable_cross_class_nms=config.cross_class_nms,
        )

        self.analysis_registry = AnalysisRegistry(
            area_growth_threshold=config.vlm_reanalyze_area_growth,
            expire_after_frames=config.vlm_registry_expire_frames,
        )

        # ── Local Qwen2-VL engine ────────────────────────────────────────────
        if use_vlm:
            import os
            if not use_compile:
                os.environ["TORCH_COMPILE_DISABLE"] = "1"

            self.vlm_engine = Qwen2VLEngine(
                model_id=config.vlm_model_id,
                max_new_tokens=config.vlm_max_new_tokens,
                use_flash_attn=config.vlm_use_flash_attn,
            )
            self.analyzer = LocalVLMAnalyzer(
                vlm_engine=self.vlm_engine,
                queue_size=config.vlm_queue_max_size,
                max_new_tokens=config.vlm_max_new_tokens,
            )
        else:
            self.vlm_engine = None
            self.analyzer = None

        # ── Display ──────────────────────────────────────────────────────────
        record_fps = getattr(self.capture, "file_fps", 30.0)
        self.display = DisplayManager(
            display_width=config.display_width + config.results_panel_width,
            display_height=config.display_height,
            panel_width=config.results_panel_width,
            window_title="Drone Analysis System — Q to quit",
            max_results=config.max_results_shown,
            save_dir=config.save_dir,
            save_detections=config.save_detections,
            record_path=self.record_path,
            record_fps=record_fps,
        ) if not headless else None

        # ── Profiler ─────────────────────────────────────────────────────────
        if self.enable_profiling:
            self.profiler = SystemProfiler()
            self.profiler.attach(detector=self.detector, analyzer=self.analyzer, capture=self.capture)
        else:
            self.profiler = None

    def start(self) -> bool:
        """Initialise all components. Loads models sequentially to avoid VRAM spikes."""
        logger.info("Starting Drone Analysis System…")

        # ── 1. Video capture ─────────────────────────────────────────────────
        if not self.capture.start():
            logger.error("Failed to start video capture. Run find_camera.py.")
            return False

        logger.info("Waiting for first frame…")
        for _ in range(50):
            if self.capture.get_latest_frame():
                break
            time.sleep(0.1)
        else:
            logger.error("No frames received from camera")
            return False
        logger.info("✓ Video capture started")

        # ── 2. YOLO-World ────────────────────────────────────────────────────
        if not self.detector.load():
            logger.error("Failed to load YOLO-World")
            return False

        # ── 3. Local VLM ────────────────────────────────────────────────────
        if self.analyzer and self.vlm_engine:
            if not self.vlm_engine.load():
                logger.error(
                    "Failed to load local VLM.\n"
                    "  Try: python main.py --no-vlm  (detection only)\n"
                    "  Or check setup_ubuntu.sh was run successfully."
                )
                return False
            self.analyzer.start()

            stats = self.vlm_engine.vram_stats()
            if stats:
                logger.info(
                    f"Total VRAM after loading all models: "
                    f"{stats['allocated_mb']:.0f} MB allocated / "
                    f"{stats['total_mb']:.0f} MB total"
                )
                
        if self.profiler:
            self.profiler.start()

        logger.info("✓ All systems ready — entering main loop")
        return True

    def stop(self):
        """Shut down all components gracefully."""
        logger.info("Shutting down...")
        self._running = False
        self.capture.stop()
        if self.analyzer:
            self.analyzer.stop()
        if self.profiler:
            self.profiler.stop()
        if self.display:
            self.display.close()

    def _on_vlm_complete(self, detection):
        """Callback when VLM analysis finishes."""
        if self.display:
            self.display.add_vlm_result(detection)

    def _yolo_worker(self):
        """Background thread to decouple YOLO inference from display rendering."""
        last_detect_frame = -1
        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue

            with self._detect_lock:
                frame_data = self._latest_frame_data
            
            if frame_data is None:
                time.sleep(0.01)
                continue
                
            frame, frame_id = frame_data
            if frame_id <= last_detect_frame:
                time.sleep(0.01)
                continue

            should_detect = (frame_id - last_detect_frame) >= config.detect_every_n_frames
            if not should_detect:
                time.sleep(0.01)
                continue

            # Run YOLO detection (this may block if GPU is busy running VLM)
            detections = self.detector.detect(frame, frame_id)
            last_detect_frame = frame_id

            if self.display:
                self.display.update_detections(detections)

            # Queue interesting detections for VLM
            if self.analyzer and detections:
                # Update registry: track active objects, expire lost ones
                active_ids = {d.track_id for d in detections if d.track_id >= 0}
                self.analysis_registry.update_frame(active_ids, frame_id)

                detections_sorted = sorted(detections,
                                            key=lambda d: d.confidence,
                                            reverse=True)

                for det in detections_sorted[:config.max_detections]:
                    if config.temporal_smoothing and not det.stable:
                        continue

                    if not self.analysis_registry.should_analyze(det):
                        det.vlm_status = "skipped"
                        continue

                    # Mark as queued in registry before submitting
                    self.analysis_registry.mark_queued(
                        det.track_id, det.area, frame_id
                    )

                    user_prompt = self.profile["vlm_user_prompt"].format(
                        label=det.label,
                        confidence=det.confidence
                    )

                    request = AnalysisRequest(
                        detection=det,
                        system_prompt=self.profile["vlm_system_prompt"],
                        user_prompt=user_prompt,
                        callback=self._on_vlm_complete,
                        priority=int(det.confidence * 100),
                        track_id=det.track_id,
                        analysis_registry=self.analysis_registry,
                    )
                    self.analyzer.submit(request)
                    
            if not self.display:
                # Headless mode log
                if self.detector.last_detection_count > 0:
                    logger.info(
                        f"Frame {frame_id}: {self.detector.last_detection_count} "
                        f"detections | VLM analyzed: "
                        f"{self.analyzer.total_analyzed if self.analyzer else 0}"
                    )

    def run(self):
        """Main processing loop. Focuses purely on display to ensure no freezing."""
        self._running = True
        
        # Start YOLO worker
        self._yolo_thread = threading.Thread(target=self._yolo_worker, daemon=True, name="YOLOWorker")
        self._yolo_thread.start()
        
        frame_id = 0
        saved_frame_count = 0

        logger.info("Entering main loop. Press Q or ESC to quit.")

        while self._running:
            # ── Get latest frame ──────────────────────────────────────────────
            packet = self.capture.get_latest_frame()
            if packet is None:
                time.sleep(0.01)
                continue

            # Push to YOLO worker
            if not self._paused:
                with self._detect_lock:
                    self._latest_frame_data = (packet.frame.copy(), packet.frame_id)

            if self._paused:
                if self.display:
                    self._render_and_handle_keys(packet.frame, packet.frame_id, 0, saved_frame_count)
                time.sleep(0.05)
                continue

            # Auto-quit when recording finishes
            if self.record_path and self.capture.is_file_source:
                if getattr(self.capture, "progress_percent", 0.0) >= 99.8:
                    logger.info("Recording saved. Reached end of video file. Quitting seamlessly.")
                    break

            # ── Render display ────────────────────────────────────────────────
            if self.display:
                result = self._render_and_handle_keys(packet.frame, packet.frame_id,
                                                       0, saved_frame_count)
                if result == "quit":
                    break
                if result == "snapshot":
                    saved_frame_count += 1
            else:
                time.sleep(0.01)

    def _render_and_handle_keys(self, frame, frame_id, last_detect_frame,
                                 saved_frame_count) -> Optional[str]:
        """Render frame and handle keyboard input. Returns action string or None."""
        detect_ms = self.detector.inference_time_ms
        vlm_total = self.analyzer.total_analyzed if self.analyzer else 0
        vlm_queued = self.analyzer.queue_size if self.analyzer else 0
        vlm_latency = self.analyzer.avg_latency_ms if self.analyzer else 0.0
        success_rate = self.analyzer.success_rate if self.analyzer else 1.0
        p95_latency = self.analyzer.p95_latency_ms if self.analyzer else 0.0

        rendered = self.display.render(
            frame=frame,
            capture_fps=self.capture.actual_fps,
            detect_ms=detect_ms,
            vlm_queued=vlm_queued,
            vlm_total=vlm_total,
            vlm_latency_ms=vlm_latency,
            use_case=config.use_case,
            frame_id=frame_id,
            # Research mode
            research_mode=self.research_mode,
            playback_speed=self.capture.playback_speed,
            progress_percent=getattr(self.capture, 'progress_percent', 0.0),
            elapsed_seconds=getattr(self.capture, 'elapsed_seconds', 0.0),
            duration_seconds=getattr(self.capture, 'duration_seconds', 0.0),
            is_file_source=getattr(self.capture, 'is_file_source', False),
            # Extended stats
            success_rate=success_rate,
            p95_latency_ms=p95_latency,
        )

        key = self.display.show(rendered)
        key = key & 0xFF

        # ── Key handling ──────────────────────────────────────────────────────
        if key in (ord('q'), ord('Q'), 27):  # Q or ESC
            logger.info("Quit requested")
            return "quit"

        elif key == ord(' '):
            self._paused = not self._paused
            logger.info("Paused" if self._paused else "Resumed")

        elif key in (ord('c'), ord('C')):
            with self.display._results_lock:
                self.display._results.clear()
            self.analysis_registry.clear()
            logger.info("Results cleared")

        elif key in (ord('s'), ord('S')):
            fname = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}_{saved_frame_count}.jpg"
            path = os.path.join(config.save_dir, fname)
            cv2.imwrite(path, frame)
            logger.info(f"Snapshot saved: {path}")
            return "snapshot"

        elif key in (ord('+'), ord('=')):
            config.yolo_conf = min(0.95, config.yolo_conf + 0.05)
            self.detector.conf_threshold = config.yolo_conf
            logger.info(f"Confidence threshold: {config.yolo_conf:.2f}")

        elif key == ord('-'):
            config.yolo_conf = max(0.05, config.yolo_conf - 0.05)
            self.detector.conf_threshold = config.yolo_conf
            logger.info(f"Confidence threshold: {config.yolo_conf:.2f}")

        elif key in (ord('v'), ord('V')):
            if self.vlm_engine:
                stats = self.vlm_engine.vram_stats()
                logger.info(
                    f"VRAM: {stats.get('allocated_mb',0):.0f} MB allocated / "
                    f"{stats.get('reserved_mb',0):.0f} MB reserved / "
                    f"{stats.get('total_mb',0):.0f} MB total"
                )

        elif key in range(ord('1'), ord('6')):
            mode_keys = list(USE_CASES.keys())
            idx = key - ord('1')
            if idx < len(mode_keys):
                new_mode = mode_keys[idx]
                config.use_case = new_mode
                self.profile = USE_CASES[new_mode]
                self.detector.update_classes(self.profile["yolo_classes"])
                self.analysis_registry.clear()
                logger.info(f"Switched to use case: {new_mode}")

        # ── Research mode keys ────────────────────────────────────────────────
        elif key == ord(']'):
            self.capture.cycle_speed(+1)

        elif key == ord('['):
            self.capture.cycle_speed(-1)

        elif key == 83 or key == ord('d'):   # Right arrow or D
            self.capture.seek_relative(+5.0)

        elif key == 81 or key == ord('a'):   # Left arrow or A
            self.capture.seek_relative(-5.0)

        elif key in (ord('l'), ord('L')):
            if hasattr(self.capture, 'loop'):
                self.capture.loop = not self.capture.loop
                logger.info(f"Loop: {'ON' if self.capture.loop else 'OFF'}")

        return None


def main():
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.vram_check:
        vram_check()
        sys.exit(0)

    if args.discover:
        discover_cameras()
        sys.exit(0)

    if args.list_modes:
        print("\nAvailable use cases:")
        for name, profile in USE_CASES.items():
            print(f"  {name:15s} — {profile['description']}")
            print(f"               Classes: {', '.join(profile['yolo_classes'][:5])}…")
        sys.exit(0)

    # ── Apply CLI overrides ───────────────────────────────────────────────────
    if args.use_case:
        config.use_case = args.use_case
    if args.source is not None:
        try:
            config.video_source = int(args.source)
        except ValueError:
            config.video_source = args.source
    if args.yolo_model:
        config.yolo_model = args.yolo_model
    if args.vlm_model:
        config.vlm_model_id = args.vlm_model

    use_vlm = not args.no_vlm
    use_compile = not getattr(args, "no_compile", False)
    research_mode = args.research or config.research_mode

    profile = USE_CASES[config.use_case]
    print_startup_banner(config.use_case, profile, use_vlm,
                         research_mode=research_mode)

    system = DroneAnalysisSystem(
        use_vlm=use_vlm,
        headless=args.no_display,
        use_compile=use_compile,
        research_mode=research_mode,
        enable_profiling=args.profile,
        record_path=args.record,
    )

    def signal_handler(sig, frame):
        logger.info("Interrupt received — shutting down…")
        system._running = False

    signal.signal(signal.SIGINT, signal_handler)

    if not system.start():
        logger.error("System startup failed")
        sys.exit(1)

    try:
        system.run()
    finally:
        system.stop()
        logger.info("Shutdown complete")
        if system.analyzer:
            logger.info(
                f"VLM analyses: {system.analyzer.total_analyzed}  "
                f"errors: {system.analyzer.total_errors}  "
                f"retries: {system.analyzer.total_retries}  "
                f"timeouts: {system.analyzer.total_timeouts}"
            )


if __name__ == "__main__":
    main()
