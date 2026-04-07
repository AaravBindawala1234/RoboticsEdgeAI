#!/usr/bin/env python3
"""
VRAM Monitor
============
Watch GPU memory usage in real time.
Run this in a second terminal while main.py is running.

Usage:
    python vram_monitor.py           # poll every 1 second
    python vram_monitor.py --hz 2    # poll twice per second
"""

import time
import argparse
import sys


def bar(used: float, total: float, width: int = 30) -> str:
    frac = min(used / max(total, 1), 1.0)
    filled = int(frac * width)
    colour = "\033[32m" if frac < 0.70 else ("\033[33m" if frac < 0.88 else "\033[31m")
    return f"{colour}{'█' * filled}{'░' * (width - filled)}\033[0m"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hz", type=float, default=1.0, help="Polling rate (Hz)")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        print("PyTorch not installed.")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("No CUDA GPU detected.")
        sys.exit(1)

    interval = 1.0 / max(args.hz, 0.1)
    name  = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024**2

    print(f"\nGPU: {name}  |  Total VRAM: {total:.0f} MB")
    print(f"Polling @ {args.hz:.1f} Hz  (Ctrl+C to stop)\n")
    print(f"  {'Time':>8}   {'Used MB':>8}  {'Free MB':>8}  {'Util%':>6}   Bar")
    print(f"  {'─'*8}   {'─'*8}  {'─'*8}  {'─'*6}   {'─'*32}")

    try:
        while True:
            alloc    = torch.cuda.memory_allocated()  / 1024**2
            reserved = torch.cuda.memory_reserved()   / 1024**2
            free     = total - reserved
            pct      = reserved / total * 100

            ts = time.strftime("%H:%M:%S")
            b  = bar(reserved, total)
            print(f"  {ts}   {alloc:>7.0f}  {free:>8.0f}  {pct:>5.1f}%   {b}  "
                  f"{reserved:.0f}/{total:.0f} MB")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == "__main__":
    main()
