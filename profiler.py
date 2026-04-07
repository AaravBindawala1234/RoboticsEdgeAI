"""
System Profiler
================
Records CPU, RAM, GPU, and VRAM utilization along with application metrics
like YOLO latency and VLM latency.
Saves data periodically to a CSV file.
"""

import os
import time
import threading
import logging
import csv
from datetime import datetime
import psutil

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

logger = logging.getLogger(__name__)

class SystemProfiler:
    def __init__(self, output_dir: str = "profiles", sample_rate: float = 0.5):
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.running = False
        self.thread = None
        self.csv_file = None
        self.csv_writer = None
        
        # System references
        self.detector = None
        self.analyzer = None
        self.capture = None
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(output_dir, f"profile_{timestamp}.csv")
        
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except pynvml.NVMLError:
                self.gpu_handle = None
                logger.warning("NVML initialized but failed to get device handle.")
        else:
            self.gpu_handle = None
            logger.warning("pynvml not available. GPU power/utilization tracking disabled.")

    def attach(self, detector=None, analyzer=None, capture=None):
        self.detector = detector
        self.analyzer = analyzer
        self.capture = capture

    def start(self):
        if self.running:
            return
            
        self.running = True
        
        # Open CSV file
        self.csv_file = open(self.filepath, mode='w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write header
        header = [
            "timestamp", "elapsed_s", 
            "cpu_percent", "ram_gb", "ram_percent",
            "gpu_percent", "vram_gb", "vram_percent", "gpu_power_w", "gpu_temp_c",
            "yolo_latency_ms", "vlm_latency_ms", "vlm_queue_size", "vlm_success_rate"
        ]
        self.csv_writer.writerow(header)
        
        self.start_time = time.time()
        
        # Sample CPU load to prevent first 0.0 return
        psutil.cpu_percent()
        
        self.thread = threading.Thread(target=self._loop, daemon=True, name="SystemProfiler")
        self.thread.start()
        logger.info(f"Profiler started. Logging to {self.filepath}")

    def stop(self):
        if not self.running:
            return
            
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
        if self.csv_file:
            self.csv_file.close()
            
        if HAS_NVML:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
                
        logger.info("Profiler stopped.")

    def _loop(self):
        while self.running:
            t0 = time.time()
            elapsed_s = t0 - self.start_time
            
            # System Metrics
            cpu_pct = psutil.cpu_percent(interval=None)
            mem = psutil.virtual_memory()
            ram_gb = mem.used / (1024**3)
            ram_pct = mem.percent
            
            # GPU Metrics
            gpu_pct, vram_gb, vram_pct, power_w, temp_c = 0.0, 0.0, 0.0, 0.0, 0.0
            if self.gpu_handle:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
                    gpu_pct = util.gpu
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                    vram_gb = mem_info.used / (1024**3)
                    vram_pct = (mem_info.used / mem_info.total) * 100
                    power_mw = pynvml.nvmlDeviceGetPowerUsage(self.gpu_handle)
                    power_w = power_mw / 1000.0
                    temp_c = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
                except pynvml.NVMLError:
                    pass

            # Application Metrics
            yolo_ms = self.detector.inference_time_ms if self.detector else 0.0
            vlm_ms = self.analyzer.avg_latency_ms if self.analyzer else 0.0
            vlm_q = self.analyzer.queue_size if self.analyzer else 0
            vlm_sr = self.analyzer.success_rate if self.analyzer else 1.0
            
            row = [
                t0, elapsed_s,
                cpu_pct, ram_gb, ram_pct,
                gpu_pct, vram_gb, vram_pct, power_w, temp_c,
                yolo_ms, vlm_ms, vlm_q, vlm_sr
            ]
            
            if self.csv_writer:
                self.csv_writer.writerow(row)
                self.csv_file.flush()
                os.fsync(self.csv_file.fileno())  # Ensure robust write
            
            # Sleep remainder of sample rate
            sleep_time = self.sample_rate - (time.time() - t0)
            if sleep_time > 0:
                time.sleep(sleep_time)

