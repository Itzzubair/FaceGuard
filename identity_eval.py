"""Optional: choose the identity threshold from data, like Assignment 3.

Point it at a folder of face images whose file names start with the person's ID,
e.g. the Yale faces from Assignment 3 (subject01.happy.png, subject01.sad.png, ...)
plus a few photos of yourself (zubair.1.jpg, zubair.2.jpg, ...).

  python identity_eval.py --folder path/to/faces

It compares every pair of images, then reports genuine/impostor score
distributions, ROC + AUC, d-prime and the EER threshold. Use the printed
threshold with:  python face_guard.py run --threshold <value>
"""
import argparse
import itertools
import os
import re

import cv2
import numpy as np

from biometric_metrics import auc, d_prime, eer, fmr_fnmr, roc_curve
from face_guard import FaceEngine, pick_face

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".pgm", ".tif", ".tiff")


def person_id(filename):
    return re.split(r"[._\-\s]", os.path.basename(filename), maxsplit=1)[0].lower()


def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None and path.lower().endswith(".gif"):
        cap = cv2.VideoCapture(path)
        ok, img = cap.read()
        cap.release()
        img = img if ok else None
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", required=True)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    engine = FaceEngine(det_score=0.6)
    feats, ids, skipped = [], [], []
    for root, _dirs, files in os.walk(args.folder):
        for name in sorted(files):
            if not name.lower().endswith(EXTS):
                continue
            path = os.path.join(root, name)
            img = read_image(path)
            if img is None:
                skipped.append(name)
                continue
            face, _n = pick_face(engine.detect(img))
            if face is None:
                skipped.append(name)
                continue
            feats.append(engine.feature(img, face))
            ids.append(person_id(name))
    print(f"{len(feats)} faces from {len(set(ids))} people; no face found in {len(skipped)} images")
    genuine, impostor = [], []
    for i, j in itertools.combinations(range(len(feats)), 2):
        s = float(feats[i] @ feats[j])
        (genuine if ids[i] == ids[j] else impostor).append(s)
    genuine, impostor = np.array(genuine), np.array(impostor)
    if not len(genuine) or not len(impostor):
        raise SystemExit("Need at least two people with two or more images each.")
    thr, fmr, tmr = roc_curve(genuine, impostor)
    area = auc(fmr, tmr)
    e, t_eer = eer(genuine, impostor)
    dp = d_prime(genuine, impostor)
    f363, n363 = fmr_fnmr(genuine, impostor, 0.363)
    report = (
        f"# Identity check evaluation\n\n"
        f"- Images used: {len(feats)} ({len(set(ids))} people), skipped: {len(skipped)}\n"
        f"- Genuine pairs: {len(genuine)}, impostor pairs: {len(impostor)}\n"
        f"- AUC: {area:.4f}\n- d-prime: {dp:.2f}\n"
        f"- EER: {100 * e:.2f}% at threshold {t_eer:.3f}\n"
        f"- At OpenCV's threshold 0.363: FMR {100 * f363:.2f}%, FNMR {100 * n363:.2f}%\n"
    )
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "identity_results.md"), "w") as f:
        f.write(report)
    print(report)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        bins = np.linspace(min(impostor.min(), genuine.min()), 1, 40)
        axes[0].hist(impostor, bins=bins, alpha=0.6, density=True, label="impostor pairs")
        axes[0].hist(genuine, bins=bins, alpha=0.6, density=True, label="genuine pairs")
        axes[0].axvline(t_eer, color="red", ls="--", label=f"EER threshold {t_eer:.3f}")
        axes[0].set_xlabel("cosine similarity")
        axes[0].set_title(f"Score distributions (d' = {dp:.2f})")
        axes[0].legend(frameon=False)
        axes[1].plot(fmr, tmr, lw=2)
        axes[1].plot([0, 1], [0, 1], ls=":", color="gray")
        axes[1].set_xlabel("False Match Rate")
        axes[1].set_ylabel("True Match Rate (1 - FNMR)")
        axes[1].set_title(f"ROC (AUC = {area:.3f})")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "identity_roc.png"), dpi=200)
        print(f"Saved {os.path.join(args.out, 'identity_roc.png')}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
