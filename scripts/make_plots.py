#!/usr/bin/env python
"""Build all result figures for the Latent Rehearsal study.

Reads the result JSONs in outputs/dlm/ and renders publication-style figures to
outputs/dlm/figs/. Runs on the HOST (matplotlib only, no GPU / no docker needed).

Figures:
  fig1_depth_sweep      : accuracy & tokens_per_forward vs R (the inverted-U)
  fig2_full_bars        : base vs R=4 vs R=8 accuracy on gsm8k & math500 (full)
  fig3_math500_levels   : per-difficulty Δ on math500 R=4 (where rehearsal helps)
  fig4_flop_accounting  : wall-clock & forward-count, base vs R=4 (the honest cost)
  fig5_signal_auc       : hyp-B cross-seed L15 over-collapse signal (the diagnosis)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/dlm"
FIG = "docs/dlm/figs"  # host-writable (outputs/dlm/figs is root-owned from docker)
os.makedirs(FIG, exist_ok=True)


def load(name):
    p = f"{OUT}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def fig1_depth_sweep():
    d = load("g1_rehearsal.json")
    if not d:
        return
    cfg = d["configs"]
    Rs = sorted(int(k[1:]) for k in cfg)
    acc = [cfg[f"R{r}"]["acc"] * 100 for r in Rs]
    tpf = [cfg[f"R{r}"]["avg_tokens_per_forward"] for r in Rs]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(Rs, acc, "o-", color="tab:blue", lw=2, label="accuracy")
    ax1.set_xlabel("rehearsal depth R"); ax1.set_ylabel("accuracy (%)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(Rs, tpf, "s--", color="tab:red", lw=2, label="tokens/forward")
    ax2.set_ylabel("tokens per forward (↑=fewer decode steps)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.axvline(4, color="gray", ls=":", alpha=0.6)
    ax1.set_title("Depth sweep (gsm8k n=40): accuracy peaks, tpf keeps rising")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig1_depth_sweep.png", dpi=140); plt.close(fig)
    print("wrote fig1_depth_sweep.png")


def fig2_full_bars():
    g4 = load("fulleval_gsm8k_R4.json"); g8 = load("fulleval_gsm8k_R8.json")
    m4 = load("fulleval_math500_R4.json"); m8 = load("fulleval_math500_R8.json")
    if not all([g4, g8, m4, m8]):
        return
    import numpy as np
    groups = ["gsm8k\n(n=1319)", "math500\n(n=500)"]
    base = [g4["base_acc"]*100, m4["base_acc"]*100]
    r4 = [g4["rehearsal_acc"]*100, m4["rehearsal_acc"]*100]
    r8 = [g8["rehearsal_acc"]*100, m8["rehearsal_acc"]*100]
    x = np.arange(len(groups)); w = 0.25
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w, base, w, label="base", color="gray")
    ax.bar(x, r4, w, label="R=4 (rehearsal)", color="tab:green")
    ax.bar(x + w, r8, w, label="R=8", color="tab:olive")
    for xi, (b, a) in enumerate(zip(base, r4)):
        ax.annotate(f"+{a-b:.1f}", (xi, a + 0.5), ha="center", fontsize=9, color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel("accuracy (%)")
    ax.set_title("Full-eval accuracy (untrained fixed-R rehearsal)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/fig2_full_bars.png", dpi=140); plt.close(fig)
    print("wrote fig2_full_bars.png")


def fig3_math500_levels():
    m = load("fulleval_math500_R4.json")
    if not m or "by_level" not in m:
        return
    bl = m["by_level"]
    levels = sorted(bl, key=lambda k: str(k))
    base = [bl[k]["base"]*100 for k in levels]
    r4 = [bl[k]["rh"]*100 for k in levels]
    import numpy as np
    x = np.arange(len(levels)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - w/2, base, w, label="base", color="gray")
    ax.bar(x + w/2, r4, w, label="R=4", color="tab:green")
    for xi, (b, a) in enumerate(zip(base, r4)):
        ax.annotate(f"{a-b:+.1f}", (xi, max(a, b) + 1), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"L{k}" for k in levels])
    ax.set_xlabel("MATH-500 difficulty level"); ax.set_ylabel("accuracy (%)")
    ax.set_title("math500 by difficulty: rehearsal helps across levels (R=4)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/fig3_math500_levels.png", dpi=140); plt.close(fig)
    print("wrote fig3_math500_levels.png")


def fig4_flop_accounting():
    f = load("flop_accounting.json")
    if not f:
        return
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8, 4))
    axL.bar(["base", "R=4\nrehearsal"], [f["t_base_s"], f["t_reh_s"]],
            color=["gray", "tab:red"])
    axL.set_ylabel("end-to-end wall-clock (s)")
    axL.set_title(f"Latency: {f['speedup_x']:.2f}x (SLOWER)")
    for i, v in enumerate([f["t_base_s"], f["t_reh_s"]]):
        axL.annotate(f"{v:.2f}s", (i, v + 0.05), ha="center")
    bf = f["base_total_forwards_est"]; rd = f["reh_decode_forwards"]; R = f["R"]
    axR.bar(["base"], [bf], color="gray", label="decode (base)")
    axR.bar(["R=4"], [rd], color="tab:green", label="decode (R=4)")
    axR.bar(["R=4"], [R], bottom=[rd], color="tab:orange", label="rehearsal")
    axR.set_ylabel("forward passes"); axR.set_title("Forward count: more, not fewer")
    axR.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/fig4_flop_accounting.png", dpi=140); plt.close(fig)
    print("wrote fig4_flop_accounting.png")


def fig5_signal_auc():
    recs = load("hyp_b_probe.json")
    if not recs:
        return
    sig = [r for r in recs if "hidden_agree" in r]
    wrong = [r["hidden_agree"] for r in sig if not r["ok"]]
    right = [r["hidden_agree"] for r in sig if r["ok"]]
    if not wrong or not right:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(right, bins=20, alpha=0.6, label=f"correct (n={len(right)})", color="tab:green")
    ax.hist(wrong, bins=20, alpha=0.6, label=f"wrong (n={len(wrong)})", color="tab:red")
    ax.set_xlabel("cross-seed L15 hidden agreement (cosine)")
    ax.set_ylabel("count")
    ax.set_title("hyp-B: wrong answers OVER-collapse (AUC 0.75)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/fig5_signal_auc.png", dpi=140); plt.close(fig)
    print("wrote fig5_signal_auc.png")


if __name__ == "__main__":
    fig1_depth_sweep()
    fig2_full_bars()
    fig3_math500_levels()
    fig4_flop_accounting()
    fig5_signal_auc()
    print(f"\nAll figures in {FIG}/")
