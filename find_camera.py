"""
Camera Discovery Utility
========================
Run this script to find which camera index corresponds to your
Walksnail Avatar HD headset or HDMI capture card.

Usage:
    python find_camera.py
"""

import cv2
import sys
import platform
import subprocess


def list_v4l2_devices():
    """On Linux, use v4l2-ctl to list human-readable device names."""
    if platform.system() != "Linux":
        return {}
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "--list-devices"], stderr=subprocess.DEVNULL
        ).decode()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    devices = {}
    current_name = None
    for line in out.splitlines():
        if not line.startswith("\t"):
            current_name = line.strip().rstrip(":")
        elif "/dev/video" in line:
            dev = line.strip()
            try:
                idx = int(dev.replace("/dev/video", ""))
                devices[idx] = current_name or dev
            except ValueError:
                pass
    return devices


def discover_cameras(max_index: int = 12):
    print("\n" + "=" * 65)
    print("  CAMERA DISCOVERY UTILITY")
    print("  Finding your Walksnail video device")
    print("=" * 65)
    print()

    is_linux = platform.system() == "Linux"
    v4l2_names = list_v4l2_devices()

    if is_linux and v4l2_names:
        print("  V4L2 devices found:")
        for idx, name in sorted(v4l2_names.items()):
            print(f"    /dev/video{idx}  —  {name}")
        print()

    print(f"  Probing camera indices 0–{max_index - 1}...")
    print()

    found = []

    for i in range(max_index):
        sys.stdout.write(f"  Trying index {i}...")
        sys.stdout.flush()

        if is_linux:
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            backend = "V4L2"
        else:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            backend = "DirectShow"

        if not cap.isOpened():
            cap = cv2.VideoCapture(i)
            backend = "default"

        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
                fourcc = "".join([chr((fourcc_int >> (8 * j)) & 0xFF) for j in range(4)])
                name = v4l2_names.get(i, "")
                name_str = f"  [{name}]" if name else ""

                print(f" ✓  {w}×{h} @ {fps:.0f} fps  [{backend}]  {fourcc}{name_str}")
                found.append({
                    "index": i, "width": w, "height": h,
                    "fps": fps, "backend": backend, "name": name,
                })

                # Prevent windows from opening constantly
                # (Preview loop removed to fix the issue)
            else:
                print(" (opened but no frames)")
            cap.release()
        else:
            print(" not available")

    print()
    print("=" * 65)

    if not found:
        print("  No cameras found!")
        print()
        if is_linux:
            print("  Troubleshooting on Ubuntu:")
            print("  ● Check device exists:  ls /dev/video*")
            print("  ● Check permissions:    sudo usermod -aG video $USER && reboot")
            print("  ● List V4L2 devices:    v4l2-ctl --list-devices")
            print("  ● Try HDMI capture card if using Walksnail HDMI out")
        else:
            print("  Troubleshooting on Windows:")
            print("  ● Check Device Manager for 'Video Capture Device'")
            print("  ● Try an HDMI capture card for Walksnail live feed")
        return

    print(f"  Found {len(found)} camera(s):\n")
    for c in found:
        tag = ""
        if c["fps"] >= 30 and c["width"] >= 1280:
            tag = "  ← likely Walksnail / capture card"
        elif c["width"] == 1280:
            tag = "  ← possible"
        print(f"  Index {c['index']}:  {c['width']}×{c['height']} @ {c['fps']:.0f} fps{tag}")
        if c["name"]:
            print(f"           Device: {c['name']}")

    # Pick best candidate
    best = next(
        (c for c in found if c["fps"] >= 30 and c["width"] >= 1280),
        found[0] if found else None,
    )
    if best:
        print()
        print(f"  RECOMMENDATION: Use index {best['index']}")
        print()
        print(f"  In config.py:")
        print(f"    video_source = {best['index']}")
        print()
        print(f"  Or on command line:")
        print(f"    python main.py --source {best['index']}")

    print("=" * 65)
    print()
    print("  Walksnail Avatar HD — Ubuntu Connection:")
    print()
    print("  Method 1: HDMI Capture Card (RECOMMENDED)")
    print("    HDMI Out → capture card → USB-C/A to laptop")
    print("    Appears as /dev/videoN with V4L2")
    print("    Recommended: Elgato Cam Link 4K, AVerMedia BU113")
    print()
    print("  Method 2: OBS Virtual Camera")
    print("    OBS Studio → HDMI source → Tools → Virtual Camera")
    print("    sudo modprobe v4l2loopback")
    print("    sudo apt install obs-studio")
    print()
    print("  Method 3: USB (NOT live video)")
    print("    Walksnail USB = file transfer only, not streaming")
    print()


if __name__ == "__main__":
    discover_cameras()
    input("\nPress Enter to exit…")

