"""
Local VLM Engine — Qwen2-VL-2B-Instruct
=====================================================
Runs entirely on your RTX laptop GPU (8 GB VRAM).

Enhancements:
  • Multi-strategy JSON parser (strict → relaxed → regex → fallback)
  • VRAM guard — skips inference when GPU memory critically low
  • Graceful degradation — pauses on consecutive failures
"""

import cv2
import json
import logging
import re
import threading
import time
import gc
from typing import Optional
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)
from transformers import BitsAndBytesConfig
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Model options in priority order.
# ─────────────────────────────────────────────────────────────────────────────
MODEL_OPTIONS = [
    {
        "id": "Qwen/Qwen2-VL-2B-Instruct",
        "method": "bnb4",
        "desc": "Qwen2-VL 2B 4-bit quantized (~1.5 GB VRAM)",
        "requires": ["qwen_vl_utils", "bitsandbytes"],
    },
]


def _check_imports(names: list) -> bool:
    import importlib
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            return False
    return True


class Qwen2VLEngine:
    """
    Single-instance Qwen2-VL inference engine.
    Thread-safe via an internal lock — only one generation at a time.

    Robustness features:
      • VRAM guard: checks available memory before inference
      • Consecutive failure tracking with automatic pause
      • Multi-strategy JSON response parsing
    """

    # Minimum free VRAM (MB) required to attempt inference
    VRAM_MIN_FREE_MB = 500
    # After this many consecutive errors, pause the worker
    MAX_CONSECUTIVE_ERRORS = 5
    # Pause duration (seconds) after too many consecutive errors
    ERROR_PAUSE_SECONDS = 10.0

    def __init__(self, model_id: Optional[str] = None,
                 max_new_tokens: int = 400,
                 use_flash_attn: bool = True):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.use_flash_attn = use_flash_attn

        self._model = None
        self._processor = None
        self._method: str = ""
        self._lock = threading.Lock()
        self._loaded = False

        # Stats
        self.last_latency_ms: float = 0.0
        self.total_inferences: int = 0
        self.vram_used_mb: float = 0.0

        # Error tracking for graceful degradation
        self._consecutive_errors: int = 0
        self._paused_until: float = 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Loading
    # ─────────────────────────────────────────────────────────────────────────

    def load(self) -> bool:
        """
        Load the model. Tries the best option first; falls back automatically.
        Returns True if a model was loaded successfully.
        """
        import torch

        if not torch.cuda.is_available():
            logger.error("No CUDA GPU found. Local VLM requires a CUDA-capable GPU.")
            return False

        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"GPU: {gpu_name}  |  VRAM: {vram_total:.1f} GB")

        # Build candidate list
        if self.model_id:
            candidates = [o for o in MODEL_OPTIONS if o["id"] == self.model_id]
            if not candidates:
                candidates = [{"id": self.model_id, "method": "bnb4",
                               "desc": f"User-specified: {self.model_id}",
                               "requires": ["bitsandbytes", "qwen_vl_utils"]}]
        else:
            candidates = MODEL_OPTIONS

        for option in candidates:
            if not _check_imports(option["requires"]):
                missing = [r for r in option["requires"] if not _check_imports([r])]
                logger.warning(f"Skipping {option['id']} — missing packages: {missing}")
                continue

            logger.info(f"Loading: {option['desc']}")
            try:
                success = self._load_model(option["id"], option["method"])
                if success:
                    self._method = option["method"]
                    self.model_id = option["id"]
                    self._loaded = True
                    self._log_vram("after load")
                    return True
            except Exception as e:
                logger.warning(f"Failed to load {option['id']}: {e}")
                self._cleanup()
                continue

        logger.error("All VLM options failed. Check setup_ubuntu.sh output.")
        return False

    def _load_model(self, model_id: str, method: str) -> bool:
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        attn_impl = "eager"
        if self.use_flash_attn:
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
                logger.info("flash-attention-2 enabled")
            except ImportError:
                logger.info("flash-attention-2 not available — using standard attention (sdpa)")
                attn_impl = "sdpa"

        if method == "awq":
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                attn_implementation=attn_impl,
                device_map="cuda",
                low_cpu_mem_usage=True,
            )
        elif method == "bnb4":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                attn_implementation=attn_impl,
                device_map="cuda",
                low_cpu_mem_usage=True,
            )
        elif method == "fp16":
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                attn_implementation=attn_impl,
                device_map="cuda",
                low_cpu_mem_usage=True,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        self._model.eval()

        self._processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28,
        )

        # Warm-up pass
        logger.info("Warming up Qwen2-VL...")
        dummy_img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        self._raw_infer(dummy_img, "You are an analyst.", "Describe this image briefly.")
        logger.info("✓ Qwen2-VL ready")
        return True

    def _cleanup(self):
        import torch, gc
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        gc.collect()
        torch.cuda.empty_cache()

    # ─────────────────────────────────────────────────────────────────────────
    # VRAM Guard
    # ─────────────────────────────────────────────────────────────────────────

    def _check_vram(self) -> bool:
        """Return True if there is enough free VRAM to run inference."""
        import torch
        if not torch.cuda.is_available():
            return False
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        free = total - reserved
        if free < self.VRAM_MIN_FREE_MB:
            logger.warning(
                f"VRAM guard: only {free:.0f} MB free "
                f"(need {self.VRAM_MIN_FREE_MB} MB) — skipping inference"
            )
            return False
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Inference
    # ─────────────────────────────────────────────────────────────────────────

    def infer(self, crop: np.ndarray, system_prompt: str, user_prompt: str) -> dict:
        """
        Run VLM analysis on a BGR numpy crop.
        Returns a dict parsed from the model's JSON response.
        Thread-safe (serialised by internal lock).
        """
        if not self._loaded or self._model is None:
            return {"error": "Model not loaded", "confidence": 0.0}

        # Check graceful degradation pause
        now = time.time()
        if now < self._paused_until:
            remaining = self._paused_until - now
            return {"error": f"Engine paused ({remaining:.0f}s remaining)", "confidence": 0.0}

        # VRAM guard
        if not self._check_vram():
            return {"error": "Insufficient VRAM", "confidence": 0.0}

        # Convert BGR → RGB PIL image
        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        pil_img = self._resize_for_inference(pil_img)

        t0 = time.time()
        try:
            with self._lock:
                raw = self._raw_infer(pil_img, system_prompt, user_prompt)

            self.last_latency_ms = (time.time() - t0) * 1000
            self.total_inferences += 1
            self._consecutive_errors = 0  # Reset on success

            result = self._parse_json(raw)
            logger.debug(f"VLM inference {self.last_latency_ms:.0f}ms → {raw[:120]}")
            return result

        except Exception as e:
            self._consecutive_errors += 1
            logger.error(
                f"VLM inference error ({self._consecutive_errors}/{self.MAX_CONSECUTIVE_ERRORS}): {e}"
            )

            # Graceful degradation
            if self._consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                self._paused_until = time.time() + self.ERROR_PAUSE_SECONDS
                logger.error(
                    f"Too many consecutive errors — pausing VLM for "
                    f"{self.ERROR_PAUSE_SECONDS:.0f}s"
                )

            return {"error": str(e), "confidence": 0.0}

    def _raw_infer(self, pil_img: Image.Image,
                   system_prompt: str, user_prompt: str) -> str:
        """Core generation call. Must be called with self._lock held."""
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text",  "text": user_prompt},
                ],
            },
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda")

        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=1.05,
            )

        generated = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, output_ids)
        ]
        response = self._processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()

        del inputs, output_ids
        return response

    # ─────────────────────────────────────────────────────────────────────────
    # Multi-strategy JSON Parser
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _resize_for_inference(img: Image.Image, max_side: int = 896) -> Image.Image:
        """Cap the longest side to avoid excessive activation VRAM."""
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return img

    @staticmethod
    def _parse_json(raw: str) -> dict:
        """
        Multi-strategy JSON extraction from model output.

        Strategy order:
          1. Strict JSON — find and parse a complete JSON object
          2. Relaxed JSON — fix trailing commas, single quotes, then parse
          3. Regex field extraction — pull key:value pairs from text
          4. Fallback — return raw text with parse_error flag
        """
        # Strategy 1: Strip markdown code fences, find strict JSON
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

            # Strategy 2: Relaxed JSON fixes
            fixed = match.group()
            # Remove trailing commas before } or ]
            fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
            # Replace single quotes with double quotes (but not in contractions)
            fixed = re.sub(r"(?<![a-zA-Z])'|'(?![a-zA-Z])", '"', fixed)
            # Fix unquoted keys
            fixed = re.sub(r'(\{|,)\s*([a-zA-Z_]\w*)\s*:', r'\1 "\2":', fixed)
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass

        # Strategy 3: Regex field extraction
        extracted = {}
        # Look for common field patterns like  "key": "value" or key: value
        patterns = [
            # "key": "value"
            (r'"(\w+)"\s*:\s*"([^"]*)"', str),
            # "key": number
            (r'"(\w+)"\s*:\s*(\d+\.?\d*)', float),
            # "key": true/false
            (r'"(\w+)"\s*:\s*(true|false)', lambda x: x == "true"),
        ]
        for pattern, converter in patterns:
            for m in re.finditer(pattern, raw, re.IGNORECASE):
                try:
                    extracted[m.group(1)] = converter(m.group(2))
                except (ValueError, TypeError):
                    extracted[m.group(1)] = m.group(2)

        if extracted and len(extracted) >= 2:
            return extracted

        # Strategy 4: Fallback — return raw text
        return {"description": raw[:500], "confidence": 0.5, "parse_error": True}

    def _log_vram(self, label: str = ""):
        import torch
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            self.vram_used_mb = used
            logger.info(f"VRAM {label}: {used:.0f} MB allocated / {reserved:.0f} MB reserved")

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def vram_stats(self) -> dict:
        import torch
        if not torch.cuda.is_available():
            return {}
        return {
            "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
            "reserved_mb":  torch.cuda.memory_reserved()  / 1024**2,
            "total_mb":     torch.cuda.get_device_properties(0).total_memory / 1024**2,
        }
