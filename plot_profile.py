"""
Plot Profile
============
Parses the generated CSV telemetry logs and visualizes system utilization
alongside pipeline performance.
"""

import os
import sys
import argparse
import glob
import pandas as pd
import matplotlib.pyplot as plt

def find_latest_profile(output_dir="profiles"):
    files = glob.glob(os.path.join(output_dir, "*.csv"))
    if not files:
        return None
    return max(files, key=os.path.getctime)

def plot_profile(csv_path: str):
    print(f"Reading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV file is empty.")
        return

    # Use elapsed time for the X axis
    t = df['elapsed_s']

    plt.style.use('dark_background')
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
    fig.patch.set_facecolor('#1e1e24')
    
    # Apply a light grid
    for ax in axes:
        ax.set_facecolor('#1e1e24')
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 1. Hardware Utilization (CPU vs GPU %)
    ax = axes[0]
    ax.plot(t, df['cpu_percent'], label='CPU Total %', color='#50dc78', linewidth=1.5)
    ax.plot(t, df['gpu_percent'], label='GPU Utilization %', color='#32c8ff', linewidth=1.5)
    ax.set_ylabel('Utilization (%)')
    ax.set_title('Compute Hardware: CPU vs GPU Utilization')
    ax.legend(loc='upper left')
    ax.set_ylim(0, 105)

    # 2. Memory Footprint (RAM vs VRAM GB)
    ax = axes[1]
    ax.plot(t, df['ram_gb'], label='System RAM (GB)', color='#50dc78', linewidth=1.5)
    ax.plot(t, df['vram_gb'], label='GPU VRAM (GB)', color='#32c8ff', linewidth=1.5)
    ax.set_ylabel('Memory (GB)')
    ax.set_title('Memory Footprint: RAM vs VRAM')
    ax.legend(loc='upper left')
    max_mem = max(df['ram_gb'].max(), df['vram_gb'].max()) * 1.2
    ax.set_ylim(0, max_mem if max_mem > 0 else 8.0)

    # 3. GPU Thermals & Power
    ax = axes[2]
    ax.plot(t, df['gpu_power_w'], label='GPU Power (W)', color='#ff5050', linewidth=1.5)
    ax.set_ylabel('Power (Watts)')
    
    ax2 = ax.twinx()
    ax2.plot(t, df['gpu_temp_c'], label='GPU Temp (°C)', color='#ffbb33', linewidth=1.5, linestyle='--')
    ax2.set_ylabel('Temperature (°C)')
    
    ax.set_title('GPU Thermals and Power Draw')
    
    # Combine legends for twinx
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

    # 4. Application Pipeline Performance
    ax = axes[3]
    yolo_line, = ax.plot(t, df['yolo_latency_ms'], label='YOLO Latency (ms)', color='#c8adc8', linewidth=1.5)
    ax.set_ylabel('YOLO Latency (ms)')
    
    # VLM latency can be high, so plot on a separate axis
    df['vlm_latency_s'] = df['vlm_latency_ms'] / 1000.0
    ax3 = ax.twinx()
    vlm_line, = ax3.plot(t, df['vlm_latency_s'], label='VLM Latency (s)', color='#f0a020', linewidth=1.5)
    ax3.set_ylabel('VLM Latency (Seconds)')
    
    ax.set_xlabel('Elapsed Time (Seconds)')
    ax.set_title('Pipeline Performance (Latency)')
    
    lines3 = [yolo_line, vlm_line]
    labels3 = [l.get_label() for l in lines3]
    ax.legend(lines3, labels3, loc='upper left')

    plt.tight_layout()
    
    out_img = csv_path.replace('.csv', '.png')
    plt.savefig(out_img, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {out_img}")
    
    # Optional interactive display
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot profiling telemetry")
    parser.add_argument("file", nargs="?", help="Specific CSV file to plot")
    parser.add_argument("--latest", action="store_true", help="Plot the most recent CSV")
    args = parser.parse_args()

    if args.file:
        plot_profile(args.file)
    elif args.latest:
        f = find_latest_profile()
        if f:
            plot_profile(f)
        else:
            print("No profiles found in 'profiles' directory.")
    else:
        f = find_latest_profile()
        if f:
            plot_profile(f)
        else:
            print("Usage: python plot_profile.py <file> | --latest")
