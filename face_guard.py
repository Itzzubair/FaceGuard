#!/usr/bin/env python3
"""
FaceGuard - "Is this Zubair?" and "Is this really Zubair?"

COMP 388/488 Biometrics course project (Loyola University Chicago, Fall 2026)
Author: Mohammed Zubair

Access is granted only when ALL THREE checks pass:

  1. Identity  - "Is this Zubair?"
     OpenCV YuNet finds the face, OpenCV SFace turns it into a 128-number
     feature vector, and we compare it with the enrolled templates using
     cosine similarity. Similarity >= threshold  ->  same person.

  2. Liveness  - "Is this really Zubair, or a photo / screen of him?"
     The system asks for a RANDOM sequence of head turns (e.g. LEFT, RIGHT,
     LEFT). We measure where the nose tip sits relative to the eyes and mouth
     (an "affine" coordinate). On a flat photo or a phone screen that number
     cannot change, no matter how the attacker tilts, rotates or moves it,
     because all five points lie on the same plane. A real 3-D head turning
     moves the nose (it sticks out of the face) so the number changes.

  3. AI anti-spoofing - "Does this look like real skin, or a screen / print?"
     A pretrained MiniFASNetV2 network (Silent-Face-Anti-Spoofing, Apache-2.0)
     looks at the face and its surroundings for screen pixels, moire, glare,
     phone bezels and print texture. It works on still frames, so even a video
     that follows the head-turn instructions is caught.

Usage (see README.md):
  python face_guard.py enroll --name Zubair
  python face_guard.py run
"""

import argparse
import csv
import os
import random
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np

try:
    import cv2
except ImportError:  # allows the pure-logic parts to be imported for testing
    cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
DET_MODEL = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
REC_MODEL = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DATA_DIR = os.path.join(HERE, "data")
ENROLL_FILE = os.path.join(DATA_DIR, "enrollment.npz")
PAD_MODEL = os.path.join(MODEL_DIR, "MiniFASNetV2.onnx")
LOG_FILE = os.path.join(DATA_DIR, "attempts_v2.csv")   # v1 results stay in attempts.csv

# ---------------------------------------------------------------- settings
COSINE_THRESHOLD = 0.363        # OpenCV's published SFace threshold (cosine)
DEFAULT_TURN_THRESHOLD = 0.12   # used if enrollment calibration fails
STEP_TIMEOUT = 6.0              # seconds allowed for each challenge step
FRONTAL_FRAMES = 8              # frames used to measure identity at start/end
MAX_MISSING_FRAMES = 10         # frames without exactly one face before failing
MAX_JUMP = 0.5                  # face centre may move at most this x face width per frame
CHALLENGE_LENGTH = 4            # 14 possible sequences that contain both directions
ENROLL_FRAMES = 10
PAD_SCALE = 2.7                 # MiniFASNetV2 looks at 2.7x the face box (includes phone edges)
PAD_THRESHOLD = 0.5             # mean "real" probability needed over the frontal frames
THERMAL_MIN = 0.25              # share of frontal frames that must show a warm face in thermal
                                # (the face detector misses some 160x120 heat frames; attacks score 0)

LABEL_KEYS = {
    "1": "genuine",               # Zubair, live, following the instructions
    "2": "impostor",              # another real person (zero-effort impostor)
    "3": "print_attack",          # printed photo of Zubair
    "4": "screen_photo_attack",   # photo of Zubair shown on a phone/tablet
    "5": "video_replay_attack",   # pre-recorded video of Zubair on a screen
    "0": "demo",                  # live demo, not used in the evaluation
}

LOG_FIELDS = [
    "timestamp", "label", "challenge", "steps_completed",
    "start_score", "end_score", "threshold",
    "identity_only_accept", "identity_pass", "liveness_pass", "access_granted",
    "fail_reason", "offset_base", "offset_min", "offset_max",
    "turn_threshold", "duration_s", "pad_score", "pad_threshold", "pad_pass",
    "thermal_score", "thermal_pass", "thermal_required",
]


# ======================================================== geometry (liveness)
def landmarks(face):
    """YuNet face row -> 5x2 array: right eye, left eye, nose tip,
    right mouth corner, left mouth corner (YuNet's naming)."""
    return np.asarray(face[4:14], dtype=np.float64).reshape(5, 2)


def nose_offset(face):
    """Affine-invariant horizontal position of the nose tip.

    Write   nose - eye_mid = a * (eye2 - eye1) + b * (mouth_mid - eye_mid)
    and return a.

    If the five points lie on one plane (a printed photo, a phone screen),
    any way of holding that plane in front of the camera changes the image
    by (approximately) an affine transform, and affine transforms keep a
    unchanged. A real head is 3-D: the nose tip sticks out, so turning the
    head left/right changes a. Returns None if the geometry is degenerate.
    """
    eye1, eye2, nose, mouth1, mouth2 = landmarks(face)
    eye_mid = (eye1 + eye2) / 2.0
    mouth_mid = (mouth1 + mouth2) / 2.0
    basis = np.column_stack([eye2 - eye1, mouth_mid - eye_mid])
    if abs(np.linalg.det(basis)) < 1e-6:
        return None
    a, _b = np.linalg.solve(basis, nose - eye_mid)
    return float(a)


def make_challenge(rng=random, length=CHALLENGE_LENGTH):
    """Random sequence of LEFT/RIGHT turns that contains both directions."""
    while True:
        seq = [rng.choice(["LEFT", "RIGHT"]) for _ in range(length)]
        if "LEFT" in seq and "RIGHT" in seq:
            return seq


def pick_face(faces):
    """Return (largest face or None, number of faces)."""
    if faces is None or len(faces) == 0:
        return None, 0
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))], len(faces)


# ================================================== one verification attempt
class Attempt:
    """State machine for one unlock attempt.

    Phases: START (frontal, identity) -> TURN i -> CENTER i -> ... -> END
    (frontal, identity again) -> DONE. Driven by update(), one call per frame,
    so it can be tested without a camera.
    """

    def __init__(self, enrollment, label="demo", threshold=COSINE_THRESHOLD,
                 rng=random, step_timeout=STEP_TIMEOUT, pad_threshold=PAD_THRESHOLD,
                 thermal_required=False, thermal_min=THERMAL_MIN):
        self.label = label
        self.threshold = threshold
        self.turn_thr = float(enrollment.get("turn_thr", DEFAULT_TURN_THRESHOLD))
        self.left_sign = float(enrollment.get("left_sign", -1.0))
        self.step_timeout = step_timeout
        self.challenge = make_challenge(rng)
        self.phase = "START"
        self.step = 0
        self.t_start = None
        self.t_phase = None
        self.recent = deque(maxlen=5)
        self.frontal_offsets = []
        self.start_scores = []
        self.end_scores = []
        self.pad_threshold = pad_threshold
        self.pad_scores = []        # AI "real" probability on the frontal frames
        self.pad_used = False
        self.thermal_scores = []    # 1 if a warm face was seen in the thermal frame
        self.thermal_used = False
        self.thermal_required = thermal_required
        self.thermal_min = thermal_min
        self.base = None
        self.all_offsets = []
        self.missing = 0
        self.missing_reason = ""
        self.last_center = None
        self.done = False
        self.result = None
        self.message = "Look straight at the camera"

    # -- helpers
    def _enter(self, phase, now):
        self.phase = phase
        self.t_phase = now

    def time_left(self, now):
        if self.t_phase is None:
            return self.step_timeout
        return max(0.0, self.step_timeout - (now - self.t_phase))

    def _finish(self, now, liveness_pass, reason=""):
        start = float(np.median(self.start_scores)) if self.start_scores else float("nan")
        end = float(np.median(self.end_scores)) if self.end_scores else float("nan")
        id_only = bool(self.start_scores) and start >= self.threshold
        id_pass = id_only and bool(self.end_scores) and end >= self.threshold
        pad = float(np.mean(self.pad_scores)) if self.pad_scores else float("nan")
        pad_pass = (not self.pad_used) or (bool(self.pad_scores) and pad >= self.pad_threshold)
        therm = float(np.mean(self.thermal_scores)) if self.thermal_scores else float("nan")
        therm_pass = (not self.thermal_used) or (bool(self.thermal_scores) and therm >= self.thermal_min)
        therm_gate = therm_pass if self.thermal_required else True
        access = bool(id_pass and liveness_pass and pad_pass and therm_gate)
        if not reason:
            if not id_pass:
                reason = "face does not match enrolled identity"
            elif not liveness_pass:
                reason = "liveness check failed"
            elif not pad_pass:
                reason = f"AI check: looks like a screen or photo (real {pad:.2f})"
            elif not therm_gate:
                reason = f"thermal: no warm face seen ({therm:.0%} of frames)"
        offs = self.all_offsets or [float("nan")]
        self.result = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "label": self.label,
            "challenge": "-".join(self.challenge),
            "steps_completed": self.step,
            "start_score": round(start, 4),
            "end_score": round(end, 4),
            "threshold": self.threshold,
            "identity_only_accept": int(id_only),
            "identity_pass": int(id_pass),
            "liveness_pass": int(bool(liveness_pass)),
            "access_granted": int(access),
            "fail_reason": "" if access else reason,
            "offset_base": round(self.base, 4) if self.base is not None else "",
            "offset_min": round(float(np.nanmin(offs)), 4),
            "offset_max": round(float(np.nanmax(offs)), 4),
            "turn_threshold": round(self.turn_thr, 4),
            "duration_s": round(now - self.t_start, 2) if self.t_start is not None else 0.0,
            "pad_score": round(pad, 4) if self.pad_used else "",
            "pad_threshold": self.pad_threshold if self.pad_used else "",
            "pad_pass": int(bool(pad_pass)) if self.pad_used else "",
            "thermal_score": round(therm, 3) if self.thermal_used else "",
            "thermal_pass": int(bool(therm_pass)) if self.thermal_used else "",
            "thermal_required": int(self.thermal_required) if self.thermal_used else "",
        }
        self.done = True
        self.phase = "DONE"
        return self.result

    def _fail(self, now, reason):
        return self._finish(now, liveness_pass=False, reason=reason)

    def _pad(self, pad_fn, face):
        if pad_fn is not None:
            self.pad_used = True
            self.pad_scores.append(float(pad_fn(face)))

    def _thermal(self, thermal_fn):
        if thermal_fn is not None:
            self.thermal_used = True
            self.thermal_scores.append(float(thermal_fn()))

    # -- main update
    def update(self, now, face, n_faces, score_fn, pad_fn=None, thermal_fn=None):
        """face: chosen YuNet row (or None); n_faces: number detected;
        score_fn(face) -> cosine similarity to the enrolled templates;
        pad_fn(face) -> AI probability that the face is real (optional)."""
        if self.done:
            return self.result
        if self.t_start is None:
            self.t_start = now
            self.t_phase = now

        # timeouts are checked every frame, even without a face
        if now - self.t_phase > self.step_timeout:
            reasons = {
                "START": "no steady frontal face",
                "TURN": f"did not turn {self.challenge[min(self.step, len(self.challenge) - 1)]} in time",
                "CENTER": "did not look straight again in time",
                "END": "no steady frontal face at the end",
            }
            return self._fail(now, reasons[self.phase])

        offset = nose_offset(face) if face is not None else None
        if face is None or n_faces != 1 or offset is None:
            self.missing += 1
            self.missing_reason = "more than one face" if n_faces > 1 else "face lost"
            if n_faces > 1:
                self.message = "Only ONE face in view, please"
            if self.missing > MAX_MISSING_FRAMES:
                return self._fail(now, self.missing_reason)
            return None
        self.missing = 0

        # continuity: the face must not jump (prevents swapping faces mid-attempt)
        x, y, w, h = [float(v) for v in face[:4]]
        center = np.array([x + w / 2.0, y + h / 2.0])
        if self.last_center is not None and np.linalg.norm(center - self.last_center) > MAX_JUMP * w:
            return self._fail(now, "face jumped (possible swap)")
        self.last_center = center

        self.recent.append(offset)
        smooth = float(np.median(self.recent))
        self.all_offsets.append(offset)

        if self.phase == "START":
            self.message = "Look straight at the camera"
            self.start_scores.append(float(score_fn(face)))
            self._pad(pad_fn, face)
            self._thermal(thermal_fn)
            self.frontal_offsets.append(offset)
            if len(self.start_scores) >= FRONTAL_FRAMES:
                self.base = float(np.median(self.frontal_offsets))
                self.recent.clear()
                self._enter("TURN", now)
            return None

        rel = smooth - self.base
        if self.phase == "TURN":
            target = self.challenge[self.step]
            self.message = f"Turn your head {target}"
            direction = self.left_sign if target == "LEFT" else -self.left_sign
            if rel * direction > self.turn_thr:
                self.step += 1
                self._enter("CENTER", now)
            elif rel * direction < -self.turn_thr:
                # turning the wrong way stops a looping video that just alternates left/right
                return self._fail(now, f"turned the wrong way (asked {target})")
            return None

        if self.phase == "CENTER":
            self.message = "Look straight again"
            if abs(rel) < 0.5 * self.turn_thr:
                if self.step >= len(self.challenge):
                    self._enter("END", now)
                else:
                    self._enter("TURN", now)
            return None

        if self.phase == "END":
            self.message = "Hold still..."
            if abs(rel) < 0.5 * self.turn_thr:
                self.end_scores.append(float(score_fn(face)))
                self._pad(pad_fn, face)
                self._thermal(thermal_fn)
                if len(self.end_scores) >= FRONTAL_FRAMES:
                    return self._finish(now, liveness_pass=True)
            return None
        return None


# ===================================================== OpenCV face engine
class FaceEngine:
    def __init__(self, det_score=0.8):
        if cv2 is None:
            sys.exit("OpenCV is not installed. Run: pip install -r requirements.txt")
        for path in (DET_MODEL, REC_MODEL):
            if not os.path.exists(path):
                sys.exit(f"Missing model file: {path}\nRun: python download_models.py")
        self.detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (320, 320), det_score, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(REC_MODEL, "")

    def detect(self, image):
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    def feature(self, image, face):
        aligned = self.recognizer.alignCrop(image, face)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float64)
        return feat / (np.linalg.norm(feat) + 1e-12)


class PassiveDetector:
    """AI anti-spoofing check (MiniFASNetV2 from Silent-Face-Anti-Spoofing, Apache-2.0).

    It looks at a crop 2.7x larger than the face, so phone bezels, screen
    glare, moire patterns and print texture are inside the picture it judges.
    Preprocessing follows the original project: BGR, raw 0-255 floats, NCHW,
    softmax over the outputs, class index 1 = real face.
    """

    def __init__(self, path=None, scale=PAD_SCALE):
        path = path or PAD_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run: python download_models.py")
        self.scale = scale
        self.size = (80, 80)
        self.session = None
        self.net = None
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            h, w = inp.shape[2], inp.shape[3]
            if isinstance(h, int) and isinstance(w, int):
                self.size = (w, h)
        except ImportError:
            self.net = cv2.dnn.readNetFromONNX(path)

    def crop(self, image, face):
        """Same box logic as Silent-Face-Anti-Spoofing's CropImage."""
        src_h, src_w = image.shape[:2]
        x, y, box_w, box_h = [float(v) for v in face[:4]]
        box_w, box_h = max(box_w, 1.0), max(box_h, 1.0)
        scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, self.scale)
        new_w, new_h = box_w * scale, box_h * scale
        cx, cy = x + box_w / 2, y + box_h / 2
        x1, y1, x2, y2 = cx - new_w / 2, cy - new_h / 2, cx + new_w / 2, cy + new_h / 2
        if x1 < 0:
            x2 -= x1
            x1 = 0
        if y1 < 0:
            y2 -= y1
            y1 = 0
        if x2 > src_w - 1:
            x1 -= x2 - src_w + 1
            x2 = src_w - 1
        if y2 > src_h - 1:
            y1 -= y2 - src_h + 1
            y2 = src_h - 1
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(x2), int(y2)
        patch = image[y1:y2 + 1, x1:x2 + 1]
        return cv2.resize(patch, self.size)

    def prob_real(self, image, face):
        patch = self.crop(image, face).astype(np.float32)
        blob = np.expand_dims(np.transpose(patch, (2, 0, 1)), 0)
        if self.session is not None:
            logits = self.session.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            logits = self.net.forward()
        logits = np.asarray(logits, dtype=np.float64).reshape(1, -1)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return float(probs[0, 1])


def similarity(feature, templates):
    """Highest cosine similarity between a feature and the enrolled templates."""
    return float(np.max(templates @ feature))


def load_enrollment(path=None):
    path = path or ENROLL_FILE
    if not os.path.exists(path):
        sys.exit("No enrollment found. Run first:  python face_guard.py enroll --name Zubair")
    d = np.load(path, allow_pickle=False)
    return {
        "name": str(d["name"]),
        "templates": d["templates"],
        "a0": float(d["a0"]),
        "turn_thr": float(d["turn_thr"]),
        "left_sign": float(d["left_sign"]),
    }


def append_log(row, path=None):
    path = path or LOG_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


# ============================================================== drawing
GREEN, RED, YELLOW, WHITE, BLACK = (60, 200, 60), (40, 40, 230), (0, 210, 255), (255, 255, 255), (0, 0, 0)


def put(img, text, org, scale=0.7, color=WHITE, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_face(img, face, color):
    x, y, w, h = [int(v) for v in face[:4]]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    for px, py in landmarks(face).astype(int):
        cv2.circle(img, (int(px), int(py)), 3, YELLOW, -1)


def draw_arrow(img, target):
    h, w = img.shape[:2]
    cy = h // 2
    if target == "LEFT":
        cv2.arrowedLine(img, (w // 2 - 60, cy), (60, cy), YELLOW, 8, tipLength=0.25)
    else:
        cv2.arrowedLine(img, (w // 2 + 60, cy), (w - 60, cy), YELLOW, 8, tipLength=0.25)


def banner(img, text, color):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h // 2 - 50), (w, h // 2 + 50), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    put(img, text, (30, h // 2 + 15), 1.1, WHITE, 3)


# ============================================================ enrollment
def enroll(args):
    engine = FaceEngine()
    cap = open_camera(args.camera)
    feats, offsets = [], []
    state, t_state, last_cap = "WAIT", time.monotonic(), 0.0
    left_vals, right_vals = [], []
    a0 = None
    print("Enrollment: look straight at the camera and press SPACE. Press Q to cancel.")
    while True:
        ok, frame = cap.read()
        if not ok:
            sys.exit("Could not read from the camera.")
        if not args.no_flip:
            frame = cv2.flip(frame, 1)
        faces = engine.detect(frame)
        face, n = pick_face(faces)
        now = time.monotonic()
        view = frame.copy()
        if face is not None:
            draw_face(view, face, GREEN if n == 1 else RED)
        off = nose_offset(face) if (face is not None and n == 1) else None

        if state == "WAIT":
            put(view, f"Enrolling {args.name}: look straight, press SPACE", (20, 40))
        elif state == "CAPTURE":
            put(view, f"Capturing face {len(feats)}/{ENROLL_FRAMES} - look straight", (20, 40))
            if off is not None and now - last_cap > 0.2:
                feats.append(engine.feature(frame, face))
                offsets.append(off)
                last_cap = now
            if len(feats) >= ENROLL_FRAMES:
                a0 = float(np.median(offsets))
                state, t_state = "LEFT", now
        elif state in ("LEFT", "RIGHT"):
            put(view, f"Calibration: slowly turn your head {state}, then back", (20, 40))
            draw_arrow(view, state)
            if off is not None:
                (left_vals if state == "LEFT" else right_vals).append(off - a0)
            if now - t_state > 4.0:
                if state == "LEFT":
                    state, t_state = "RIGHT", now
                else:
                    break
        cv2.imshow("FaceGuard - enrollment", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            cap.release()
            cv2.destroyAllWindows()
            sys.exit("Enrollment cancelled.")
        if key == ord(" ") and state == "WAIT":
            state, t_state = "CAPTURE", now
    cap.release()
    cv2.destroyAllWindows()

    left_sign, turn_thr = -1.0, DEFAULT_TURN_THRESHOLD
    if left_vals and right_vals:
        dl = max(left_vals, key=abs)
        # the RIGHT phase may still start from the left turn, so only look at the other side
        opposite = [v for v in right_vals if np.sign(v) == -np.sign(dl)]
        dr = max(opposite, key=abs) if opposite else 0.0
        if np.sign(dl) != np.sign(dr) and min(abs(dl), abs(dr)) > 0.04:
            left_sign = float(np.sign(dl))
            turn_thr = float(np.clip(0.45 * min(abs(dl), abs(dr)), 0.06, 0.25))
            print(f"Calibration OK: left turn {dl:+.3f}, right turn {dr:+.3f}")
        else:
            print(f"Calibration unclear (left {dl:+.3f}, right {dr:+.3f}); using defaults.")
    templates = np.vstack(feats)
    sims = templates @ templates.T
    self_sim = sims[np.triu_indices(len(feats), 1)].mean()
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(ENROLL_FILE, name=args.name, templates=templates, a0=a0,
             turn_thr=turn_thr, left_sign=left_sign)
    print(f"Saved {ENROLL_FILE}")
    print(f"  templates: {len(feats)}, mean self-similarity: {self_sim:.3f}")
    print(f"  turn threshold: {turn_thr:.3f}, left sign: {left_sign:+.0f}")


# ================================================================ run
def run(args):
    enr = load_enrollment()
    engine = FaceEngine()
    pad = None
    if not args.no_pad:
        try:
            pad = PassiveDetector()
            print("AI anti-spoofing check: ON (MiniFASNetV2)")
        except Exception as exc:  # noqa: BLE001
            print(f"AI anti-spoofing check: OFF ({exc})")
    tcam = None
    if args.thermal is not None:
        try:
            from thermal import open_thermal
            tcam = open_thermal(args.thermal, rotate=args.thermal_rotate)
            mode = (f"REQUIRED (4th check, warm face in >= {getattr(args, 'thermal_min', THERMAL_MIN):.0%} of frames)"
                    if args.thermal_check else "shown and logged")
            print(f"Thermal camera {args.thermal}: ON, {mode}")
        except Exception as exc:  # noqa: BLE001
            print(f"Thermal camera: OFF ({exc})")
    cap = open_camera(args.camera)
    label = "demo"
    attempt, result, result_until = None, None, 0.0
    print(__doc__)
    print("Keys: 1 genuine | 2 impostor | 3 print | 4 screen photo | 5 video replay | 0 demo")
    print("      SPACE start attempt | Q quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            sys.exit("Could not read from the camera.")
        if not args.no_flip:
            frame = cv2.flip(frame, 1)
        faces = engine.detect(frame)
        face, n = pick_face(faces)
        now = time.monotonic()
        view = frame.copy()

        def score_fn(f):
            return similarity(engine.feature(frame, f), enr["templates"])

        pad_fn = (lambda f: pad.prob_real(frame, f)) if pad is not None else None

        warm, heat = 0.0, None
        if tcam is not None:
            if tcam.read() is not None:
                warm = tcam.warm_face()
                heat = tcam.colorize(width=320, mirror=not args.no_flip)
        thermal_fn = (lambda: warm) if tcam is not None else None

        if attempt is not None:
            res = attempt.update(now, face, n, score_fn, pad_fn, thermal_fn)
            if res is not None:
                result, result_until = res, now + 3.0
                append_log(res)
                print(f"[{res['label']}] access={res['access_granted']} "
                      f"identity={res['start_score']}/{res['end_score']} "
                      f"challenge={res['liveness_pass']} ai_real={res['pad_score']} "
                      f"thermal={res['thermal_score']} {res['fail_reason']}")
                attempt = None

        if face is not None:
            draw_face(view, face, GREEN if n == 1 else RED)
        put(view, f"Label: {label}   (keys 0-5)", (20, 30), 0.6)
        put(view, f"Enrolled: {enr['name']}", (20, 58), 0.6)

        if attempt is not None:
            put(view, attempt.message, (20, view.shape[0] - 60), 1.0, YELLOW, 3)
            if attempt.phase == "TURN":
                draw_arrow(view, attempt.challenge[attempt.step])
            left = attempt.time_left(now)
            bar_w = int((view.shape[1] - 40) * left / attempt.step_timeout)
            cv2.rectangle(view, (20, view.shape[0] - 30), (20 + bar_w, view.shape[0] - 18), YELLOW, -1)
            put(view, f"Step {min(attempt.step + 1, len(attempt.challenge))}/{len(attempt.challenge)}",
                (view.shape[1] - 170, 30), 0.6)
        elif result is not None and now < result_until:
            if result["access_granted"]:
                banner(view, f"ACCESS GRANTED - welcome {enr['name']}", GREEN)
            else:
                banner(view, "ACCESS DENIED", RED)
                put(view, result["fail_reason"], (30, view.shape[0] // 2 + 90), 0.8, WHITE, 2)
            ai = result["pad_score"]
            ai_txt = f"  AI real {ai:.2f}" if isinstance(ai, float) and ai == ai else ""
            th = result["thermal_score"]
            ai_txt += f"  heat {'YES' if result['thermal_pass'] else 'NO'}" if isinstance(th, float) and th == th else ""
            put(view, f"identity {result['start_score']:.2f} (thr {result['threshold']:.2f})  "
                      f"turns {'PASS' if result['liveness_pass'] else 'FAIL'}{ai_txt}",
                (30, view.shape[0] // 2 - 70), 0.7)
        else:
            put(view, "Press SPACE to unlock", (20, view.shape[0] - 40), 1.0, WHITE, 3)

        if args.debug and face is not None:
            off = nose_offset(face)
            if off is not None:
                put(view, f"nose offset {off:+.3f}", (20, 86), 0.6, YELLOW)
            if pad is not None:
                put(view, f"AI real {pad.prob_real(frame, face):.2f}", (20, 114), 0.6, YELLOW)

        if heat is not None:
            from thermal import draw_panel
            draw_panel(view, heat, warm >= 0.5)
        cv2.imshow("FaceGuard", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        ch = chr(key) if key < 128 else ""
        if ch in LABEL_KEYS and attempt is None:
            label = LABEL_KEYS[ch]
        if key == ord(" ") and attempt is None:
            attempt = Attempt(enr, label=label, threshold=args.threshold,
                              pad_threshold=args.pad_threshold,
                              thermal_required=bool(args.thermal_check and tcam is not None),
                              thermal_min=getattr(args, "thermal_min", THERMAL_MIN))
            result = None
    cap.release()
    if tcam is not None:
        tcam.release()
    cv2.destroyAllWindows()


def open_camera(index):
    if os.name == "nt":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Try --camera 1")
    return cap


def main():
    p = argparse.ArgumentParser(description="FaceGuard: face verification + liveness challenge")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("enroll", help="register your face")
    pe.add_argument("--name", default="Zubair")
    pr = sub.add_parser("run", help="unlock demo + data collection")
    pr.add_argument("--threshold", type=float, default=COSINE_THRESHOLD,
                    help="identity cosine threshold (default 0.363, or use identity_eval.py)")
    pr.add_argument("--debug", action="store_true", help="show the nose offset value")
    pr.add_argument("--pad-threshold", type=float, default=PAD_THRESHOLD,
                    help="AI anti-spoofing: mean real probability needed (default 0.5)")
    pr.add_argument("--no-pad", action="store_true", help="turn the AI anti-spoofing check off")
    pr.add_argument("--thermal", default=None,
                    help="'p1' for the Thermal Master P1, or the camera index of a webcam-style thermal camera")
    pr.add_argument("--thermal-rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="turn the P1 picture upright if it appears sideways or upside down")
    pr.add_argument("--thermal-check", action="store_true",
                    help="make 'warm face seen in thermal' a 4th required check")
    pr.add_argument("--thermal-min", type=float, default=THERMAL_MIN,
                    help="share of frontal frames that must show a warm face (default 0.25)")
    for sp in (pe, pr):
        sp.add_argument("--camera", type=int, default=0)
        sp.add_argument("--no-flip", action="store_true", help="do not mirror the image")
    args = p.parse_args()
    if args.cmd == "enroll":
        enroll(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
