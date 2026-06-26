#!/usr/bin/env python
"""Render the 'how rehearsal reshapes the input' figures (base vs ours), the diffusion
analog of an image-diffusion noise→structure panel. Host-only (matplotlib).

Reads outputs/dlm/rehearsal_dyn.json (from rehearsal_dynamics.py). Figures -> docs/dlm/figs/:
  figR1_conf_heatmaps : 16x16 per-position confidence heatmaps across rehearsal steps
                        r=0 (base, no self-cond) → r=R. The structure that emerges.
  figR2_picard        : self-cond norm and step-to-step change ||s^r - s^{r-1}|| vs r
                        (Picard convergence to the self-consistent prior s*).
  figR3_pca_traj      : L15 & final hidden 2D-PCA trajectory over rehearsal steps.
  figR4_text_canvas   : the argmax-token canvas preview text at r=0 vs r=R (gibberish→structure).
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs/dlm"
FIG = "docs/dlm/figs"
os.makedirs(FIG, exist_ok=True)
D = json.load(open(f"{OUT}/rehearsal_dyn.json"))
R = D["R"]
item = D["items"][0]            # use the first item for the panels
steps = item["steps"]


def figR1_conf_heatmaps():
    side = int(len(steps[0]["conf"]) ** 0.5)   # 16
    ncol = len(steps)
    fig, axes = plt.subplots(1, ncol, figsize=(2.0 * ncol, 2.4))
    for j, st in enumerate(steps):
        grid = np.array(st["conf"][: side * side]).reshape(side, side)
        ax = axes[j]
        im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis")
        ttl = "base\n(r=0)" if st["r"] == 0 else f"r={st['r']}"
        ax.set_title(ttl, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Per-position confidence (self-conditioning input) — base → rehearsed",
                 fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="max softmax prob")
    fig.savefig(f"{FIG}/figR1_conf_heatmaps.png", dpi=140, bbox_inches="tight"); plt.close(fig)
    print("wrote figR1_conf_heatmaps.png")


def figR2_picard():
    # Normalised step change Δ_r = ‖s^r − s^{r-1}‖ / (‖s^{r-1}‖+ε) for EACH item, plus
    # mean confidence. Honest: convergence is item-dependent (some refine, some don't).
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 4))
    for it in D["items"]:
        sts = it["steps"]
        rs = [s["r"] for s in sts]
        dr = [sts[i]["d_norm"] / (sts[i-1]["s_norm"] + 1e-6) if i > 0 else 0.0
              for i in range(len(sts))]
        cm = [s["conf_mean"] for s in sts]
        axL.plot(rs[1:], dr[1:], "o-", lw=1.8, alpha=0.85, label=f"item {it['idx']}")
        axR.plot(rs, cm, "s-", lw=1.8, alpha=0.85, label=f"item {it['idx']}")
    axL.set_xlabel("rehearsal step r"); axL.set_ylabel("Δ_r = ‖s^r−s^{r-1}‖ / ‖s^{r-1}‖")
    axL.set_title("Normalised state change (NOT a clean contraction)")
    axL.axhline(0, color="gray", lw=0.5); axL.legend(fontsize=8)
    axR.set_xlabel("rehearsal step r"); axR.set_ylabel("mean per-position confidence")
    axR.set_title("Confidence rises monotonically (→ over-collapse risk)")
    axR.legend(fontsize=8)
    fig.suptitle("Picard-STYLE refinement: confidence rises, but Δ_r doesn't uniformly shrink")
    fig.tight_layout(); fig.savefig(f"{FIG}/figR2_picard.png", dpi=140); plt.close(fig)
    print("wrote figR2_picard.png")


def figR3_pca_traj():
    # stack pooled hidden across all items & steps, PCA to 2D, then plot per-item traj
    H15, HN = [], []
    for it in D["items"]:
        for st in it["steps"]:
            H15.append(st["h15_pool"]); HN.append(st["hN_pool"])
    def pca2(X):
        X = np.array(X); Xc = X - X.mean(0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Xc @ Vt[:2].T
    P15 = pca2(H15); PN = pca2(HN)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    k = 0
    for it in D["items"]:
        m = len(it["steps"])
        seg15 = P15[k:k + m]; segN = PN[k:k + m]; k += m
        a1.plot(seg15[:, 0], seg15[:, 1], "-o", ms=3, alpha=0.8)
        a1.scatter(seg15[0, 0], seg15[0, 1], c="k", marker="s", zorder=5)   # r=0 base
        a2.plot(segN[:, 0], segN[:, 1], "-o", ms=3, alpha=0.8)
        a2.scatter(segN[0, 0], segN[0, 1], c="k", marker="s", zorder=5)
    a1.set_title("L15 hidden trajectory (■=base r0)"); a1.set_xlabel("PC1"); a1.set_ylabel("PC2")
    a2.set_title("final hidden trajectory (■=base r0)"); a2.set_xlabel("PC1")
    fig.suptitle("Rehearsal moves the latent away from base toward a conditional equilibrium "
                 "(item-dependent, not a single shared prior)")
    fig.tight_layout(); fig.savefig(f"{FIG}/figR3_pca_traj.png", dpi=140); plt.close(fig)
    print("wrote figR3_pca_traj.png")


def figR4_text_canvas():
    fig, ax = plt.subplots(figsize=(9, 3.2)); ax.axis("off")
    lines = [f"Q: {item['question']}", ""]
    for st in steps:
        tag = "base r=0" if st["r"] == 0 else f"r={st['r']}    "
        prev = st["preview"].replace("\n", " ")[:70]
        lines.append(f"[{tag}] {prev}")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8)
    ax.set_title("argmax-token canvas preview: gibberish (base) → structure (rehearsed)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(f"{FIG}/figR4_text_canvas.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote figR4_text_canvas.png")


if __name__ == "__main__":
    figR1_conf_heatmaps()
    figR2_picard()
    figR3_pca_traj()
    figR4_text_canvas()
    print(f"\nrehearsal-dynamics figures in {FIG}/")
