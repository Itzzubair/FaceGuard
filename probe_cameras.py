"""Finds every camera this laptop can read: the normal webcam, a Windows Hello
infrared (IR) camera if there is one, and the Thermal Master P1 if it shows up
as a normal camera. Plug the thermal camera in BEFORE running this.

  python probe_cameras.py

It saves one snapshot per camera in probe/ and prints a table. Send the table
(and the snapshots) back so the next liveness check can be built on whichever
sensor works.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "probe")
DET_MODEL = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")


def list_windows_devices():
    if os.name != "nt":
        return
    cmd = ("Get-PnpDevice -PresentOnly | Where-Object { $_.Class -in @('Camera','Image') "
           "-or $_.InstanceId -match 'VID_3474' -or $_.FriendlyName -match 'IR|Thermal|Infrared' } | "
           "Format-Table -AutoSize Status, Class, FriendlyName, InstanceId | Out-String -Width 220")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=30).stdout
        print("Windows camera-like devices:")
        print(out.strip() or "  (none found)")
        if "VID_3474" in out.upper():
            print("  -> Thermal Master camera (USB vendor 3474) is plugged in.")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not list devices: {exc}")


def detector():
    if not os.path.exists(DET_MODEL):
        return None
    return cv2.FaceDetectorYN.create(DET_MODEL, "", (320, 320), 0.6, 0.3, 50)


def count_faces(det, img):
    if det is None:
        return "-"
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    return 0 if faces is None else len(faces)


def main():
    os.makedirs(OUT, exist_ok=True)
    list_windows_devices()
    backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if os.name == "nt" else [("ANY", cv2.CAP_ANY)]
    det = detector()
    print("\nLook at the laptop while this runs (about 30 seconds).\n")
    print(f"{'camera':>6} {'backend':>7} {'size':>11} {'gray?':>6} {'bright':>6} {'faces':>5}  snapshot")
    found = 0
    for idx in range(6):
        for name, be in backends:
            cap = cv2.VideoCapture(idx, be)
            if not cap.isOpened():
                cap.release()
                continue
            frame = None
            for _ in range(25):  # IR emitters and thermal shutters need a moment
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            cap.release()
            if frame is None:
                print(f"{idx:>6} {name:>7}  opened but gave no frames")
                continue
            found += 1
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            h, w = frame.shape[:2]
            gray = bool(np.abs(frame[..., 0].astype(int) - frame[..., 2].astype(int)).mean() < 2)
            path = os.path.join(OUT, f"camera{idx}_{name}.jpg")
            cv2.imwrite(path, frame)
            print(f"{idx:>6} {name:>7} {w:>5}x{h:<5} {str(gray):>6} {frame.mean():6.0f} "
                  f"{count_faces(det, frame):>5}  {os.path.relpath(path, HERE)}")
    if not found:
        print("No cameras could be read.")
    print("\nHints: a grey-only camera that is not your webcam is usually the IR (Windows Hello) camera.")
    print("A tiny or very odd size (e.g. 160x120, 256x192, 256x384) is usually the thermal camera.")
    print("Send this table and the pictures in the probe folder.")


if __name__ == "__main__":
    sys.exit(main())
