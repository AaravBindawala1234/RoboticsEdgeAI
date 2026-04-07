"""
Drone Feed Analysis System - Configuration
==========================================
Edit this file to switch use cases and tune thresholds.
"""

import os
from dataclasses import dataclass
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# USE CASE PROFILES
# Each profile defines: what YOLO-World looks for + VLM prompt context
# ─────────────────────────────────────────────────────────────────────────────

USE_CASES = {
    "industrial": {
        "description": "Industrial infrastructure fault detection",
        "yolo_classes": [
            "hammer","crack", "corrosion", "rust", "damage", "leak", "fire", "smoke",
            "broken pipe", "structural damage", "electrical fault", "oil spill",
            "chemical spill", "equipment failure", "missing component",
            "deformation", "hole", "fracture","pen","trash can", "person","whale logo", 
            "forklift","fan", "crates"
        ],
        "vlm_system_prompt": (
            "You are an expert industrial safety and maintenance engineer analyzing "
            "drone footage for fault detection. You have deep expertise in structural "
            "engineering, mechanical systems, electrical systems, and hazardous materials.\n\n"
            "When given a detection, respond with a JSON object containing:\n"
            "- identified_object: string — what this object ACTUALLY is (correct the label if YOLO misidentified it)\n"
            "- fault_confirmed: boolean\n"
            "- fault_type: string (e.g. 'structural crack', 'corrosion', 'electrical hazard')\n"
            "- severity: 'critical' | 'high' | 'medium' | 'low' | 'none'\n"
            "- description: detailed 2-3 sentence technical description\n"
            "- immediate_action: what should be done right now\n"
            "- confidence: 0.0-1.0\n\n"
            "Be precise and conservative. Only confirm faults you are highly confident about."
        ),
        "vlm_user_prompt": "Analyze this drone image crop for industrial faults. Detection context: '{label}' detected with {confidence:.1%} confidence. What exactly is visible and is this a genuine fault requiring attention?",
        "alert_severities": ["critical", "high"],
        "min_detection_confidence": 0.25,
    },

    "military": {
        "description": "Personnel and threat detection",
        "yolo_classes": [
            "person", "soldier", "vehicle", "truck", "car", "weapon",
            "armed person", "group of people", "sniper position", "campfire",
            "tent", "military vehicle", "aircraft", "boat", "suspicious object"
        ],
        "vlm_system_prompt": (
            "You are a military intelligence analyst reviewing drone surveillance footage. "
            "Your role is threat assessment and target identification.\n\n"
            "When given a detection, respond with a JSON object containing:\n"
            "- identified_object: string — what this object ACTUALLY is (correct the label if YOLO misidentified it)\n"
            "- threat_confirmed: boolean\n"
            "- entity_type: string (e.g. 'armed combatant', 'civilian', 'military vehicle')\n"
            "- threat_level: 'hostile' | 'suspicious' | 'unknown' | 'friendly' | 'civilian'\n"
            "- count: estimated number of entities if multiple\n"
            "- description: tactical description of what you observe\n"
            "- recommended_action: tactical recommendation\n"
            "- confidence: 0.0-1.0\n\n"
            "Be accurate. Do not make assumptions. State uncertainty clearly."
        ),
        "vlm_user_prompt": "Analyze this aerial surveillance image. Detection: '{label}' with {confidence:.1%} confidence. Provide threat assessment.",
        "alert_severities": ["hostile", "suspicious"],
        "min_detection_confidence": 0.20,
    },

    "search_rescue": {
        "description": "Search and rescue operations",
        "yolo_classes": [
            "person", "injured person", "swimmer", "life vest", "debris",
            "shelter", "signal fire", "signal mirror", "waving person",
            "boat", "raft", "vehicle wreck", "collapsed structure"
        ],
        "vlm_system_prompt": (
            "You are a search and rescue coordinator analyzing drone footage. "
            "Your goal is to locate survivors and assess the situation.\n\n"
            "When given a detection, respond with a JSON object containing:\n"
            "- identified_object: string — what this object ACTUALLY is (correct the label if YOLO misidentified it)\n"
            "- survivor_found: boolean\n"
            "- entity_type: string\n"
            "- condition: 'conscious_mobile' | 'conscious_immobile' | 'unknown' | 'not_survivor'\n"
            "- location_description: describe location relative to surroundings\n"
            "- description: what you observe\n"
            "- priority: 'immediate' | 'high' | 'medium' | 'low'\n"
            "- confidence: 0.0-1.0"
        ),
        "vlm_user_prompt": "SAR drone footage analysis. Detection: '{label}' with {confidence:.1%} confidence. Assess if this is a survivor needing rescue.",
        "alert_severities": ["immediate", "high"],
        "min_detection_confidence": 0.15,
    },

    "wildlife": {
        "description": "Wildlife monitoring and anti-poaching",
        "yolo_classes": [
            "elephant", "rhino", "lion", "tiger", "leopard", "giraffe",
            "buffalo", "zebra", "poacher", "armed person", "vehicle",
            "snare", "trap", "fire", "suspicious activity"
        ],
        "vlm_system_prompt": (
            "You are a wildlife conservation expert and anti-poaching analyst reviewing "
            "drone footage.\n\n"
            "When given a detection, respond with a JSON object containing:\n"
            "- identified_object: string — what this object ACTUALLY is (correct the label if YOLO misidentified it)\n"
            "- species: string or 'human'\n"
            "- count: number of individuals\n"
            "- is_threat: boolean (poaching threat)\n"
            "- behavior: observed behavior description\n"
            "- health_status: 'healthy' | 'injured' | 'unknown' | 'not_applicable'\n"
            "- description: what you observe\n"
            "- alert_required: boolean\n"
            "- confidence: 0.0-1.0"
        ),
        "vlm_user_prompt": "Wildlife monitoring drone footage. Detection: '{label}' with {confidence:.1%} confidence. Identify species and assess any threats.",
        "alert_severities": [],
        "min_detection_confidence": 0.20,
    },

    "general": {
        "description": "General purpose object detection and analysis",
        "yolo_classes": [
            "person", "vehicle", "fire", "smoke", "flood", "damage",
            "animal", "object of interest", "unusual activity"
        ],
        "vlm_system_prompt": (
            "You are an expert analyst reviewing aerial drone footage. "
            "Provide detailed, accurate descriptions of what you observe.\n\n"
            "When given a detection, respond with a JSON object containing:\n"
            "- identified_object: string — what this object ACTUALLY is (correct the label if YOLO misidentified it)\n"
            "- object_type: string\n"
            "- description: detailed 2-3 sentence description\n"
            "- notable_features: list of notable features\n"
            "- context: surrounding environment context\n"
            "- requires_attention: boolean\n"
            "- confidence: 0.0-1.0"
        ),
        "vlm_user_prompt": "Analyze this aerial drone footage crop. Detection: '{label}' with {confidence:.1%} confidence. What do you observe?",
        "alert_severities": [],
        "min_detection_confidence": 0.25,
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SystemConfig:
    # ── Active use case ───────────────────────────────────────────────────────
    use_case: str = "industrial"          # Key from USE_CASES dict above

    # ── Video source ─────────────────────────────────────────────────────────
    # Options:
    #   0, 1, 2, …         V4L2 device index  (/dev/video0 etc.)
    #                      Run: python find_camera.py   to discover
    #   "realsense"        Intel RealSense D4xx/L500 via librealsense SDK
    #                      Uses colour stream only; depth is disabled.
    #                      Install: pip install pyrealsense2
    #   "/path/to/file.mp4"  Video file (loops automatically)
    video_source: object = 0  # ← change to 0/1/2 for V4L2 or capture card
    target_fps: int = 30
    capture_width: int = 1280
    capture_height: int = 720

    # ── YOLO-World model ──────────────────────────────────────────────────────
    # Options: yolov8s-worldv2, yolov8m-worldv2, yolov8x-worldv2
    yolo_model: str = "yolov8x-worldv2"
    yolo_device: str = "auto"
    yolo_imgsz: int = 640
    yolo_conf: float = 0.05
    yolo_iou: float = 0.45
    detect_every_n_frames: int = 3        # Faster than 3 since YOLO-S/M is quicker
    max_detections: int = 20

    # ── Local VLM Engine ────────────────────────────────
    # Runs fully on your RTX Laptop GPU cleanly alongside YOLO.
    vlm_mode: str = "local"
    vlm_model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    vlm_use_flash_attn: bool = True       # Requires flash-attn package (see setup_ubuntu.sh)
    vlm_max_new_tokens: int = 400         # Max tokens to generate per analysis
    vlm_queue_max_size: int = 30          # Increased to handle bursts (all objects should fit)
    vlm_crop_padding: float = 0.15
    vlm_min_bbox_area: int = 1500
    vlm_reanalyze_area_growth: float = 0.5   # Re-analyze when bbox area grows 50%+ (clearer view)
    vlm_registry_expire_frames: int = 15     # Expire registry entries after track disappears this many frames

    # ── Display ───────────────────────────────────────────────────────────────
    display_width: int = 1280
    display_height: int = 720
    show_all_detections: bool = True
    show_fps: bool = True
    show_confidence: bool = True
    results_panel_width: int = 400
    max_results_shown: int = 5

    # ── Research mode ─────────────────────────────────────────────────────────
    research_mode: bool = False             # Enabled via --research CLI flag
    default_playback_speed: float = 1.0     # 0.25, 0.5, 1.0, 2.0, 4.0

    # ── Detection stability ──────────────────────────────────────────────────
    temporal_smoothing: bool = True         # Require detection in 2+ consecutive frames
    stability_min_frames: int = 2           # Min consecutive frames to promote to "stable"
    stability_iou_threshold: float = 0.4    # IoU to match detections across frames
    cross_class_nms: bool = True            # Merge overlapping same-semantic-class boxes

    # ── Logging & Saving ──────────────────────────────────────────────────────
    save_detections: bool = True
    save_dir: str = "detections"
    log_level: str = "INFO"

    # ── Alert sounds (Linux: uses paplay / aplay) ─────────────────────────────
    enable_alerts: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# COLOR SCHEME (BGR for OpenCV)
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "pending":    (180, 180, 180),   # Grey  - YOLO detected, VLM pending
    "analyzing":  (0, 180, 255),     # Orange - VLM analyzing
    "confirmed":  (0, 60, 255),      # Red   - VLM confirmed threat/fault
    "low":        (0, 200, 100),     # Green - Low severity
    "medium":     (0, 200, 255),     # Yellow - Medium severity
    "high":       (0, 120, 255),     # Orange - High severity
    "critical":   (0, 0, 255),       # Red   - Critical
    "none":       (100, 200, 100),   # Green - No fault confirmed
    "panel_bg":   (20, 20, 20),      # Dark background
    "text":       (240, 240, 240),   # Light text
    "accent":     (0, 200, 100),     # Green accent
}


# Active config instance
config = SystemConfig()
