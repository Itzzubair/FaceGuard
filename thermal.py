"""Thermal camera support for FaceGuard (Thermal Master P1 or any thermal
camera that Windows shows as a normal camera).

Why thermal: a phone screen, a printed photo or a video can copy what a face
LOOKS like, but not its body heat. In a thermal image a real face is a warm
face-shaped pattern (warm skin, cooler hair, glasses look cold). A screen held
up to the camera shows no warm face at all.

The check is simple and needs no temperature calibration: run the YuNet face
detector on the (contrast-stretched) thermal image. A live person -> a face is
found; a photo or screen -> no face in the heat picture.

  python thermal.py --p1            live webcam + heat view for the Thermal Master P1
  python thermal.py --camera 1      same, for a thermal camera that Windows shows as a webcam
  (S saves a screenshot, Q quits)

The P1 is read through the open-source p3-ir-camera driver
(https://github.com/jvdillon/p3-ir-camera), which needs the WinUSB driver
(installed with Zadig for USB ID 3474:45C2). Close Thermal Studio first:
only one program can use the camera at a time.
"""
import argparse
import glob
import os
import sys
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
DET_MODEL = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")


class ThermalCam:
    def __init__(self, index, split="auto", det_score=0.5):
        self.index = index
        self.split = split
        self.cap = None
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(index, be)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.cap = cap
                    break
            cap.release()
        if self.cap is None:
            raise RuntimeError(f"thermal camera {index} could not be opened")
        self.detector = None
        if os.path.exists(DET_MODEL):
            self.detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (160, 120), det_score, 0.3, 20)
        self.last_gray = None
        self.last_faces = np.empty((0, 15), np.float32)

    def _heat_part(self, frame):
        """Some thermal cameras send the picture and raw data stacked in one tall frame."""
        h, w = frame.shape[:2]
        if self.split == "top" or (self.split == "auto" and h >= 1.4 * w):
            return frame[: h // 2]
        return frame

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        frame = self._heat_part(frame)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        self.last_gray = gray
        return gray

    def faces(self, gray=None):
        gray = self.last_gray if gray is None else gray
        if gray is None or self.detector is None:
            return np.empty((0, 15), np.float32)
        # upscale tiny thermal frames so the detector sees a reasonable face size
        scale = max(1.0, 320.0 / gray.shape[1])
        img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else gray
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None:
            faces = np.empty((0, 15), np.float32)
        else:
            faces = faces.copy()
            faces[:, :14] /= scale
        self.last_faces = faces
        return faces

    def warm_face(self):
        """1.0 if a face-shaped heat pattern is visible in the latest thermal frame, else 0.0."""
        return 1.0 if len(self.faces()) > 0 else 0.0

    def colorize(self, gray=None, width=320, mirror=False):
        gray = self.last_gray if gray is None else gray
        if gray is None:
            return None
        color = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        scale = width / color.shape[1]
        color = cv2.resize(color, (width, int(color.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        if mirror:
            color = cv2.flip(color, 1)
        for f in self.last_faces:
            x, y, fw, fh = [int(v * scale) for v in f[:4]]
            if mirror:
                x = width - x - fw
            cv2.rectangle(color, (x, y), (x + fw, y + fh), (255, 255, 255), 2)
        return color

    def release(self):
        if self.cap is not None:
            self.cap.release()


def _import_p3():
    """Import the p3-ir-camera driver, also looking next to the FaceGuard folder."""
    try:
        import p3_camera  # noqa: F401
    except ImportError:
        for d in glob.glob(os.path.join(os.path.dirname(HERE), "p3-ir-camera*")) + \
                glob.glob(os.path.join(HERE, "p3-ir-camera*")):
            if os.path.exists(os.path.join(d, "p3_camera.py")):
                sys.path.insert(0, d)
                break
    import p3_camera
    return p3_camera


class P1Thermal:
    """Thermal Master P1 via p3-ir-camera: 160x120 IR picture + temperature in degrees C.

    A background thread keeps reading frames so FaceGuard never waits for the camera.
    warm_face(): a face is found in the thermal picture AND its skin is at body
    temperature (30-40 C). A phone screen or a printed photo shows no warm face.
    """

    SKIN_MIN, SKIN_MAX = 26.0, 40.0   # P1 is +-2 C and reads skin low at ~0.5 m; rooms sit near 20-22 C
    VIEW_MIN, VIEW_MAX = 20.0, 38.0   # colour scale for the heat picture

    def __init__(self, det_score=0.5, rotate=0):
        self.rotate = int(rotate) % 360
        p3 = _import_p3()
        self._p3 = p3
        self.cam = p3.P3Camera(config=p3.get_model_config(p3.Model.P1))
        self.cam.connect()
        self.name, self.firmware = self.cam.init()
        self.cam.start_streaming()
        self.detector = None
        if os.path.exists(DET_MODEL):
            self.detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (480, 360), det_score, 0.3, 20)
        self._lock = threading.Lock()
        self._ir = None
        self._celsius = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.last_faces = np.empty((0, 15), np.float32)
        self.last_face_temp = float("nan")
        self.last_gray = None
        self.last_celsius = None
        t0 = time.time()
        while self._celsius is None and time.time() - t0 < 5:
            time.sleep(0.05)
        if self._celsius is None:
            raise RuntimeError("P1 connected but sent no frames")

    def _loop(self):
        while self._running:
            try:
                ir, raw = self.cam.read_frame_both()
            except Exception:  # noqa: BLE001  (USB hiccup or shutter click)
                time.sleep(0.05)
                continue
            if ir is None or raw is None:
                continue
            celsius = np.asarray(self._p3.raw_to_celsius(raw), dtype=np.float32)
            with self._lock:
                self._ir, self._celsius = ir, celsius

    def read(self):
        with self._lock:
            if self._celsius is None:
                return None
            ir, celsius = self._ir, self._celsius.copy()
        k = self.rotate // 90   # turn the picture upright if the camera is mounted sideways
        if k:
            ir, celsius = np.rot90(ir, -k), np.rot90(celsius, -k)
        self.last_gray = np.ascontiguousarray(ir)
        self.last_celsius = np.ascontiguousarray(celsius)
        return self.last_gray

    def faces(self):
        if self.last_gray is None or self.detector is None:
            return np.empty((0, 15), np.float32)
        scale = 3.0
        img = cv2.resize(self.last_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None:
            faces = np.empty((0, 15), np.float32)
        else:
            faces = faces.copy()
            faces[:, :14] /= scale
        self.last_faces = faces
        return faces

    def face_temperature(self, face):
        x, y, w, h = [int(round(v)) for v in face[:4]]
        H, W = self.last_celsius.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            return float("nan")
        return float(np.percentile(self.last_celsius[y0:y1, x0:x1], 90))

    def warm_face(self):
        faces = self.faces()
        self.last_face_temp = float("nan")
        if len(faces) == 0:
            return 0.0
        big = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
        self.last_face_temp = self.face_temperature(big)
        ok = self.SKIN_MIN <= self.last_face_temp <= self.SKIN_MAX
        return 1.0 if ok else 0.0

    def colorize(self, gray=None, width=320, mirror=False):
        if self.last_celsius is None:
            return None
        norm = (np.clip(self.last_celsius, self.VIEW_MIN, self.VIEW_MAX) - self.VIEW_MIN) / (self.VIEW_MAX - self.VIEW_MIN)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        scale = width / color.shape[1]
        color = cv2.resize(color, (width, int(color.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        if mirror:
            color = cv2.flip(color, 1)
        for f in self.last_faces:
            x, y, fw, fh = [int(v * scale) for v in f[:4]]
            if mirror:
                x = width - x - fw
            cv2.rectangle(color, (x, y), (x + fw, y + fh), (255, 255, 255), 2)
        if self.last_face_temp == self.last_face_temp:
            cv2.putText(color, f"face {self.last_face_temp:.1f} C", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
        hot = float(np.nanmax(self.last_celsius))
        cv2.putText(color, f"max {hot:.1f} C", (8, color.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return color

    def release(self):
        self._running = False
        try:
            self._thread.join(timeout=1.0)
            self.cam.stop_streaming()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.cam.disconnect()
        except Exception:  # noqa: BLE001
            pass


def open_thermal(spec, rotate=0):
    """'p1' -> Thermal Master P1 driver; a number -> a thermal camera Windows shows as a webcam."""
    spec = str(spec).strip().lower()
    if spec == "p1":
        return P1Thermal(rotate=rotate)
    return ThermalCam(int(spec))


def draw_panel(view, thermal, warm, top=70, margin=20):
    """Picture-in-picture heat view in the top-right corner of the FaceGuard window."""
    if thermal is None:
        return
    th, tw = thermal.shape[:2]
    H, W = view.shape[:2]
    if th + top + 40 > H or tw + margin > W:
        return
    x0 = W - tw - margin
    view[top:top + th, x0:x0 + tw] = thermal
    color = (60, 200, 60) if warm else (40, 40, 230)
    cv2.rectangle(view, (x0 - 2, top - 2), (x0 + tw + 1, top + th + 1), color, 2)
    label = "THERMAL: warm face" if warm else "THERMAL: no warm face"
    cv2.putText(view, label, (x0, top + th + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(view, label, (x0, top + th + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description="Live webcam + thermal side-by-side view")
    p.add_argument("--p1", action="store_true", help="use the Thermal Master P1 (p3-ir-camera driver)")
    p.add_argument("--camera", type=int, default=1, help="thermal camera index (see probe_cameras.py)")
    p.add_argument("--webcam", type=int, default=0)
    p.add_argument("--split", choices=["auto", "top", "none"], default="auto")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="turn the P1 picture upright (if your face shows sideways or upside down)")
    args = p.parse_args()
    tcam = P1Thermal(rotate=args.rotate) if args.p1 else ThermalCam(args.camera, split=args.split)
    be = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    web = cv2.VideoCapture(args.webcam, be)
    out_dir = os.path.join(HERE, "probe")
    os.makedirs(out_dir, exist_ok=True)
    print("Q quits, S saves a screenshot to the probe folder.")
    n = 0
    while True:
        gray = tcam.read()
        if gray is None:
            print("thermal camera stopped sending frames")
            break
        warm = tcam.warm_face()
        heat = tcam.colorize(width=480, mirror=True)
        ok, frame = web.read()
        if ok:
            frame = cv2.flip(frame, 1)
            h = heat.shape[0]
            frame = cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]), h))
            view = np.hstack([frame, heat])
        else:
            view = heat
        temp = getattr(tcam, "last_face_temp", float("nan"))
        label = (f"warm face detected ({temp:.1f} C)" if temp == temp else "warm face detected") if warm else "no warm face"
        cv2.putText(view, f"THERMAL: {label}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, f"THERMAL: {label}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (60, 200, 60) if warm else (40, 40, 230), 2, cv2.LINE_AA)
        cv2.imshow("FaceGuard - webcam + thermal", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            n += 1
            path = os.path.join(out_dir, f"thermal_shot_{int(time.time())}_{n}.png")
            cv2.imwrite(path, view)
            print("saved", path)
    tcam.release()
    web.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if cv2 is None:
        sys.exit("OpenCV is not installed")
    main()
