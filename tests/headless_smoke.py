"""Runs the real enroll() and run() loops with a fake camera, fake models and
scripted key presses, to catch UI/loop bugs without a webcam.

  python tests/headless_smoke.py
"""
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_guard as fg  # noqa: E402
import simulate  # noqa: E402

cv2 = fg.cv2
clock = {"t": 1000.0}
fg.time.monotonic = lambda: clock["t"]          # simulated 30 fps clock

state = {"yaw": 0.0, "keys": [], "target": 0.0}


class FakeCap:
    def read(self):
        clock["t"] += 1 / 30
        step = np.clip(state["target"] - state["yaw"], -2.5, 2.5)
        state["yaw"] += step
        return True, np.full((720, 1280, 3), 90, np.uint8)

    def release(self):
        pass


class FakeEngine:
    def __init__(self, *a, **k):
        self.v = np.ones(128) / np.sqrt(128)

    def detect(self, image):
        return simulate.project(simulate.FACE3D, simulate.rot(state["yaw"])).reshape(1, 15).astype(np.float32)

    def feature(self, image, face):
        return self.v


class FakePad:
    def __init__(self, *a, **k):
        pass

    def prob_real(self, image, face):
        return 0.93


import thermal as th  # noqa: E402


class FakeThermal:
    def __init__(self, *a, **k):
        self.last_faces = np.empty((0, 15), np.float32)

    def read(self):
        return np.full((120, 160), 128, np.uint8)

    def warm_face(self):
        return 1.0

    def colorize(self, gray=None, width=320, mirror=False):
        return np.full((240, width, 3), 100, np.uint8)

    def release(self):
        pass


th.ThermalCam = FakeThermal
fg.FaceEngine = FakeEngine
fg.PassiveDetector = FakePad
fg.open_camera = lambda idx: FakeCap()
cv2.imshow = lambda *a: None
cv2.destroyAllWindows = lambda: None


def scripted_wait(_ms):
    return state["keys"].pop(0) if state["keys"] else 255


cv2.waitKey = scripted_wait
tmp = tempfile.mkdtemp()
fg.DATA_DIR = tmp
fg.ENROLL_FILE = os.path.join(tmp, "enrollment.npz")
fg.LOG_FILE = os.path.join(tmp, "attempts.csv")


class Args:
    name = "Zubair"
    camera = 0
    no_flip = False
    threshold = fg.COSINE_THRESHOLD
    pad_threshold = fg.PAD_THRESHOLD
    no_pad = False
    thermal = 1          # fake thermal camera below
    thermal_check = True
    thermal_rotate = 0
    thermal_min = 0.25
    debug = True


# ---- enrollment: SPACE, then the user turns left (yaw -30) and right (yaw +30)
orig_wait = cv2.waitKey


def enroll_wait(_ms):
    t = clock["t"]
    if not hasattr(enroll_wait, "t0"):
        enroll_wait.t0 = t
        return ord(" ")
    el = t - enroll_wait.t0
    cap_end = 10 * 0.25 + 0.5
    if el < cap_end:
        state["target"] = 0.0
    elif el < cap_end + 4:
        state["target"] = -30.0  # LEFT in the mirrored view
    else:
        state["target"] = 30.0
    return 255


cv2.waitKey = enroll_wait
fg.enroll(Args())
enr = fg.load_enrollment(fg.ENROLL_FILE)
print("enrolled:", enr["name"], enr["templates"].shape, "turn_thr", round(enr["turn_thr"], 3), "left_sign", enr["left_sign"])

# ---- run: press 1 (genuine), SPACE, follow the challenge, then Q
cv2.waitKey = scripted_wait
state["keys"] = [ord("1"), ord(" ")]
state["yaw"] = 0.0
orig_update = fg.Attempt.update


def follow(self, now, face, n, score_fn, pad_fn=None, thermal_fn=None):
    if self.phase == "TURN":
        want = self.challenge[self.step]
        state["target"] = 30.0 * (enr["left_sign"] if want == "LEFT" else -enr["left_sign"])
    else:
        state["target"] = 0.0
    res = orig_update(self, now, face, n, score_fn, pad_fn, thermal_fn)
    if res is not None:
        state["keys"] += [255] * 100 + [ord("q")]
    return res


fg.Attempt.update = follow
fg.run(Args())
print(open(fg.LOG_FILE).read())
log = open(fg.LOG_FILE).read()
assert "genuine" in log and ",0.93," in log, "AI score should be logged"
assert log.strip().splitlines()[-1].endswith(",1.0,1,1"), "thermal score should be logged and required"
print("HEADLESS SMOKE TEST PASSED")
