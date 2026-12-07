"""Camera-free tests of FaceGuard's liveness logic using a synthetic 3-D face.

  python tests/simulate.py

1. Flat photo test: a frontal face printed on a plane, held at random angles
   and distances -> the nose offset barely changes.
2. Real head test: the same face as 3-D points turning left/right -> the
   nose offset changes a lot.
3. End-to-end: drive the Attempt state machine with a simulated genuine user,
   a waved/tilted photo, and a looping left-right video.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from face_guard import Attempt, nose_offset  # noqa: E402

# 3-D landmark model in cm: x right, y down, z toward the camera
FACE3D = np.array([
    [-3.2, 0.0, 0.0],   # eye on the image left
    [3.2, 0.0, 0.0],    # eye on the image right
    [0.0, 3.5, 2.0],    # nose tip (sticks out of the face)
    [-2.4, 6.5, 0.3],   # mouth corner
    [2.4, 6.5, 0.3],    # mouth corner
])
FLAT = FACE3D * np.array([1, 1, 0])  # the same face printed flat on paper
F, CX, CY = 900.0, 640.0, 360.0


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return rz @ rx @ ry


def project(points, R, dist=50.0, shift=(0.0, 0.0), noise=0.0, rng=None):
    p = (points - points.mean(0)) @ R.T
    z = dist - p[:, 2]
    uv = np.column_stack([F * p[:, 0] / z + CX + shift[0], F * p[:, 1] / z + CY + shift[1]])
    if noise and rng is not None:
        uv += rng.normal(0, noise, uv.shape)
    x0, y0 = uv.min(0) - 40
    w, h = uv.max(0) - uv.min(0) + 80
    return np.concatenate([[x0, y0, w, h], uv.reshape(-1), [0.95]])


def test_flat_vs_real():
    rng = np.random.default_rng(1)
    base = nose_offset(project(FLAT, rot()))
    flat = []
    for _ in range(2000):
        R = rot(rng.uniform(-50, 50), rng.uniform(-40, 40), rng.uniform(-30, 30))
        flat.append(nose_offset(project(FLAT, R, dist=rng.uniform(25, 70))) - base)
    flat = np.abs(flat)
    real = {yaw: nose_offset(project(FACE3D, rot(yaw))) for yaw in (-30, -15, 0, 15, 30)}
    print("1) Flat photo held at random angles (yaw +-50, pitch +-40, roll +-30, 25-70 cm):")
    print(f"   change in nose offset: median {np.median(flat):.4f}, 99th pct {np.percentile(flat, 99):.4f}, max {flat.max():.4f}")
    print("2) Real 3-D head turning:")
    for yaw, a in real.items():
        print(f"   yaw {yaw:+3d} deg -> nose offset {a:+.3f}")
    turn = abs(real[30] - real[0])
    assert np.percentile(flat, 99) < 0.45 * turn * 0.6, "flat photo moves the cue too much"
    assert real[30] * real[-30] < 0, "left and right turns must have opposite signs"
    return 0.45 * min(abs(real[30] - real[0]), abs(real[-30] - real[0]))


class Sim:
    """30 fps simulator feeding Attempt.update()."""

    def __init__(self, enrollment, label, seed):
        self.att = Attempt(enrollment, label=label, rng=random.Random(seed))
        self.rng = np.random.default_rng(seed)
        self.t = 0.0

    def run(self, face_at, score, max_s=60, pad=None):
        pad_fn = None
        if pad is not None:
            pad_fn = lambda f: float(np.clip(pad + self.rng.normal(0, 0.1), 0, 1))  # noqa: E731
        while not self.att.done and self.t < max_s:
            face = face_at(self.t, self.att)
            self.att.update(self.t, face, 1, lambda f: score + self.rng.normal(0, 0.02), pad_fn)
            self.t += 1 / 30
        return self.att.result


def genuine_user(left_sign, rng, reaction=0.5):
    state = {"yaw": 0.0, "since": 0.0, "phase": None}

    def face_at(t, att):
        if att.phase != state["phase"]:
            state["phase"], state["since"] = att.phase, t
        target = 0.0
        if att.phase == "TURN" and t - state["since"] > reaction:
            # a left turn moves the nose offset in the left_sign direction; yaw>0 gives a>0
            want = att.challenge[att.step]
            target = 30.0 * (left_sign if want == "LEFT" else -left_sign)
        step = np.clip(target - state["yaw"], -2.5, 2.5)  # ~75 deg/s
        state["yaw"] += step
        return project(FACE3D, rot(state["yaw"], rng.normal(0, 2), rng.normal(0, 2)), noise=1.0, rng=rng)
    return face_at


def waved_photo(rng):
    def face_at(t, att):
        R = rot(40 * np.sin(1.3 * t), 25 * np.sin(0.9 * t), 15 * np.sin(0.7 * t))
        return project(FLAT, R, dist=40 + 10 * np.sin(0.5 * t), noise=1.0, rng=rng)
    return face_at


def looping_video(rng, period=3.0, start_left=True):
    """A pre-recorded video of the real person alternating LEFT, RIGHT, LEFT..."""
    def face_at(t, att):
        phase = (t % (2 * period)) / (2 * period)
        yaw = 30 * np.sin(2 * np.pi * phase) * (-1 if start_left else 1)
        return project(FACE3D, rot(yaw), noise=1.0, rng=rng)
    return face_at


def test_end_to_end(turn_thr):
    enr = {"turn_thr": turn_thr, "left_sign": -1.0}
    rng = np.random.default_rng(7)
    out = {}
    out["genuine"] = [Sim(enr, "genuine", s).run(genuine_user(-1.0, rng), 0.72) for s in range(100)]
    out["impostor"] = [Sim(enr, "impostor", s).run(genuine_user(-1.0, rng), 0.12) for s in range(100)]
    out["photo"] = [Sim(enr, "print_attack", s).run(waved_photo(rng), 0.60) for s in range(100)]
    out["video"] = [Sim(enr, "video_replay_attack", s).run(looping_video(rng, start_left=bool(s % 2)), 0.65)
                    for s in range(200)]
    print("3) End-to-end simulation (identity score: genuine 0.72, impostor 0.12, photo 0.60, video 0.65):")
    for k, res in out.items():
        idonly = np.mean([r["identity_only_accept"] for r in res])
        live = np.mean([r["liveness_pass"] for r in res])
        acc = np.mean([r["access_granted"] for r in res])
        reasons = {}
        for r in res:
            if r["fail_reason"]:
                reasons[r["fail_reason"]] = reasons.get(r["fail_reason"], 0) + 1
        top = ", ".join(f"{k2} x{v}" for k2, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:3])
        print(f"   {k:9s} identity-only {100 * idonly:5.1f}%  liveness {100 * live:5.1f}%  "
              f"ACCESS {100 * acc:5.1f}%  dur {np.median([r['duration_s'] for r in res]):.1f}s  {top}")
    assert np.mean([r["access_granted"] for r in out["genuine"]]) > 0.95
    assert np.mean([r["access_granted"] for r in out["impostor"]]) == 0
    assert np.mean([r["access_granted"] for r in out["photo"]]) == 0
    return out


def test_with_ai_check(turn_thr):
    """Same simulation, plus a stand-in for the AI check (real faces ~0.9,
    screens ~0.2): a video that follows the turns is now rejected too."""
    enr = {"turn_thr": turn_thr, "left_sign": -1.0}
    rng = np.random.default_rng(11)
    gen = [Sim(enr, "genuine", s).run(genuine_user(-1.0, rng), 0.72, pad=0.9) for s in range(100)]
    vid = [Sim(enr, "video_replay_attack", s).run(looping_video(rng, start_left=bool(s % 2)), 0.65, pad=0.2)
           for s in range(200)]
    g = np.mean([r["access_granted"] for r in gen])
    v = np.mean([r["access_granted"] for r in vid])
    v_turns = np.mean([r["liveness_pass"] for r in vid])
    print("4) With the AI check (stand-in scores: real 0.9, screen 0.2):")
    print(f"   genuine ACCESS {100 * g:5.1f}%   video passed turns {100 * v_turns:4.1f}% -> ACCESS {100 * v:4.1f}%")
    assert g > 0.95 and v == 0
    assert all(r["pad_pass"] == 0 for r in vid if r["liveness_pass"])


if __name__ == "__main__":
    thr = test_flat_vs_real()
    print(f"   -> calibrated turn threshold would be {thr:.3f}")
    test_end_to_end(thr)
    test_with_ai_check(thr)
    print("ALL TESTS PASSED")
