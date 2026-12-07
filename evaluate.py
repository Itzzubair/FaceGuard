"""Turns the attempts log (written by `face_guard.py run`) into results tables and charts.

  python evaluate.py                          -> uses data/attempts_v2.csv (FaceGuard v2, with the AI check)
  python evaluate.py --log data/attempts.csv  -> the first (v1) experiment

Outputs in results/ (or --out): results.md, acceptance.png, scores.png and,
when the AI check was on, ai_scores.png.

Metrics (ISO/IEC 30107-3 names, as used in face anti-spoofing papers):
  FNMR   genuine attempts whose identity check failed
  FMR    impostor attempts whose identity check passed
  BPCER  genuine ("bona fide") attempts rejected by a liveness check
  APCER  attack attempts that passed a liveness check (per attack type)
  IAPMR  attack attempts that would unlock a system with ONLY the identity check
"""
import argparse
import csv
import os

import numpy as np

from biometric_metrics import auc, d_prime, eer, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ATTACKS = ["print_attack", "screen_photo_attack", "video_replay_attack"]
ORDER = ["genuine", "impostor"] + ATTACKS
NICE = {
    "genuine": "Genuine (Zubair, live)",
    "impostor": "Impostor (other person)",
    "print_attack": "Printed photo",
    "screen_photo_attack": "Photo on phone screen",
    "video_replay_attack": "Video replay on screen",
}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("label") in ORDER]
    for r in rows:
        for k in ("identity_only_accept", "identity_pass", "liveness_pass", "access_granted"):
            r[k] = int(r[k])
        for k in ("start_score", "end_score", "threshold", "duration_s", "pad_score", "pad_threshold"):
            r[k] = _f(r.get(k))
        r["has_pad"] = r.get("pad_pass", "") not in ("", None)
        r["pad_pass"] = int(r["pad_pass"]) if r["has_pad"] else None
        r["id_turns"] = int(r["identity_pass"] and r["liveness_pass"])
    return rows


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def rate(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else float("nan")


def summarize(rows):
    by = {lab: [r for r in rows if r["label"] == lab] for lab in ORDER}
    with_pad = any(r["has_pad"] for r in rows)
    thr = rows[0]["threshold"]
    lines = ["# FaceGuard results", "",
             f"Total labelled attempts: {len(rows)}",
             f"Identity threshold (cosine): {thr:.3f}"]
    if with_pad:
        pthr = np.nanmax([r["pad_threshold"] for r in rows])
        lines.append(f"AI anti-spoofing threshold (mean real probability): {pthr:.2f}")
    lines.append("")
    head = "| Presentation | Attempts | Identity check passed | Head turns passed |"
    sep = "|---|---|---|---|"
    if with_pad:
        head += " AI check passed |"
        sep += "---|"
    head += " ACCESS GRANTED | Median identity score |"
    sep += "---|---|"
    if with_pad:
        head += " Median AI real score |"
        sep += "---|"
    head += " Median time (s) |"
    sep += "---|"
    lines += [head, sep]
    for lab in ORDER:
        g = by[lab]
        if not g:
            continue
        line = (f"| {NICE[lab]} | {len(g)} | {pct(rate(g, 'identity_only_accept'))} | "
                f"{pct(rate(g, 'liveness_pass'))} |")
        if with_pad:
            line += f" {pct(rate(g, 'pad_pass'))} |"
        line += f" **{pct(rate(g, 'access_granted'))}** | {np.nanmedian([r['start_score'] for r in g]):.3f} |"
        if with_pad:
            line += f" {np.nanmedian([r['pad_score'] for r in g]):.2f} |"
        line += f" {np.nanmedian([r['duration_s'] for r in g]):.1f} |"
        lines.append(line)

    lines += ["", "## Error rates", ""]
    gen, imp = by["genuine"], by["impostor"]
    if gen:
        lines.append(f"- FNMR (genuine rejected by identity check): {pct(1 - rate(gen, 'identity_only_accept'))}")
        lines.append(f"- BPCER, head turns (genuine failing the turns): {pct(1 - rate(gen, 'liveness_pass'))}")
        if with_pad:
            lines.append(f"- BPCER, AI check (genuine judged fake): {pct(1 - rate(gen, 'pad_pass'))}")
        lines.append(f"- Genuine attempts granted access: {pct(rate(gen, 'access_granted'))}")
    if imp:
        lines.append(f"- FMR (impostor accepted by identity check): {pct(rate(imp, 'identity_only_accept'))}")
    for lab in ATTACKS:
        a = by[lab]
        if not a:
            continue
        line = (f"- {NICE[lab]}: IAPMR (fools identity alone) {pct(rate(a, 'identity_only_accept'))}, "
                f"APCER head turns {pct(rate(a, 'liveness_pass'))}")
        if with_pad:
            line += f", APCER AI check {pct(rate(a, 'pad_pass'))}"
        line += f", fools full system {pct(rate(a, 'access_granted'))}"
        lines.append(line)
    all_att = [r for lab in ATTACKS for r in by[lab]]
    if all_att:
        lines.append(f"- All attacks: identity alone unlocked {pct(rate(all_att, 'identity_only_accept'))}, "
                     f"identity + head turns {pct(rate(all_att, 'id_turns'))}, "
                     f"full FaceGuard {pct(rate(all_att, 'access_granted'))}")

    if with_pad:
        bona = np.array([r["pad_score"] for r in gen if not np.isnan(r["pad_score"])])
        att = np.array([r["pad_score"] for r in all_att if not np.isnan(r["pad_score"])])
        if len(bona) and len(att):
            _t, fmr, tmr = roc_curve(bona, att)
            e, t_e = eer(bona, att)
            lines += ["", "## AI anti-spoofing score (real vs attack)", "",
                      f"- Live attempts: {len(bona)}, attack attempts: {len(att)}",
                      f"- AUC: {auc(fmr, tmr):.3f}, d-prime: {d_prime(bona, att):.2f}",
                      f"- EER: {100 * e:.1f}% at threshold {t_e:.2f}"]

    fails = {}
    for r in rows:
        if not r["access_granted"] and r["fail_reason"]:
            fails.setdefault(r["label"], {}).setdefault(r["fail_reason"], 0)
            fails[r["label"]][r["fail_reason"]] += 1
    if fails:
        lines += ["", "## Why attempts were denied", ""]
        for lab in ORDER:
            if lab in fails:
                reasons = ", ".join(f"{k} ({v})" for k, v in sorted(fails[lab].items(), key=lambda kv: -kv[1]))
                lines.append(f"- {NICE[lab]}: {reasons}")
    return "\n".join(lines) + "\n", by, thr, with_pad


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def charts(by, thr, with_pad, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return
    labs = [lab for lab in ORDER if by[lab]]
    names = [NICE[lab].replace(" (", "\n(") for lab in labs]
    x = np.arange(len(labs))
    series = [("Identity check only", "identity_only_accept", "#9aa5b1"),
              ("Identity + head turns", "id_turns", "#7fa7f0")]
    if with_pad:
        series.append(("FaceGuard v2 (identity + turns + AI check)", "access_granted", "#2f6fde"))
    else:
        series[1] = ("FaceGuard (identity + liveness)", "access_granted", "#2f6fde")
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, key, color) in enumerate(series):
        vals = [100 * rate(by[lab], key) for lab in labs]
        bars = ax.bar(x - 0.4 + width * (i + 0.5), vals, width, label=name, color=color)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%",
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Attempts that unlocked (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Who gets in? Each extra check removes more attacks", pad=34)
    ax.legend(frameon=False, ncol=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "acceptance.png"), dpi=200)
    plt.close(fig)

    rng = np.random.default_rng(0)
    plots = [("start_score", "Cosine similarity to enrolled Zubair", thr,
              "Identity scores: photos and screens look like Zubair to the face matcher", "scores.png")]
    if with_pad:
        pthr = np.nanmax([r["pad_threshold"] for lab in labs for r in by[lab]])
        plots.append(("pad_score", "AI check: probability the face is real", pthr,
                      "AI anti-spoofing scores: live face vs photos and screens", "ai_scores.png"))
    for key, ylabel, line, title, fname in plots:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, lab in enumerate(labs):
            s = np.array([r[key] for r in by[lab]], float)
            s = s[~np.isnan(s)]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s, s=35, alpha=0.8)
        ax.axhline(line, color="red", ls="--", lw=1.5, label=f"threshold {line:.3g}")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False)
        _style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=200)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=os.path.join(HERE, "data", "attempts_v2.csv"))
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    args = p.parse_args()
    if not os.path.exists(args.log):
        raise SystemExit(f"No log found at {args.log}. Run `python face_guard.py run` first.")
    rows = load(args.log)
    if not rows:
        raise SystemExit("The log has no labelled attempts (labels 1-5).")
    os.makedirs(args.out, exist_ok=True)
    text, by, thr, with_pad = summarize(rows)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(text)
    charts(by, thr, with_pad, args.out)
    print(text)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
