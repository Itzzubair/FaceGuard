"""Biometric metrics used in class (scores are SIMILARITIES: higher = more alike)."""
import numpy as np


def fmr_fnmr(genuine, impostor, threshold):
    """False Match Rate and False Non-Match Rate at one threshold."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    fmr = float(np.mean(impostor >= threshold)) if impostor.size else float("nan")
    fnmr = float(np.mean(genuine < threshold)) if genuine.size else float("nan")
    return fmr, fnmr


def roc_curve(genuine, impostor):
    """Returns thresholds, FMR and TMR (= 1 - FNMR) for every candidate threshold."""
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    thr = np.unique(np.concatenate([genuine, impostor]))
    thr = np.concatenate([[thr[0] - 1e-6], thr, [thr[-1] + 1e-6]])
    fmr = np.array([np.mean(impostor >= t) for t in thr])
    tmr = np.array([np.mean(genuine >= t) for t in thr])
    return thr, fmr, tmr


def auc(fmr, tmr):
    fmr, tmr = np.asarray(fmr, float), np.asarray(tmr, float)
    order = np.lexsort((tmr, fmr))  # by FMR, then TMR, so ties form vertical steps
    x, y = fmr[order], tmr[order]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def eer(genuine, impostor):
    """Equal Error Rate and the threshold where FMR ~= FNMR."""
    thr, fmr, tmr = roc_curve(genuine, impostor)
    fnmr = 1.0 - tmr
    i = int(np.argmin(np.abs(fmr - fnmr)))
    return float((fmr[i] + fnmr[i]) / 2.0), float(thr[i])


def d_prime(genuine, impostor):
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    return float(abs(genuine.mean() - impostor.mean()) /
                 np.sqrt((genuine.var() + impostor.var()) / 2.0 + 1e-12))
