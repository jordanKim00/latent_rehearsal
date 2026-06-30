#!/usr/bin/env python
"""Figure for the mechanism: warm-start = step-0 uncertainty collapse. Host matplotlib."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "docs/figs"; os.makedirs(FIG, exist_ok=True)
R = json.load(open("outputs/dlm/warmstart_ab.json"))


def figM_mechanism():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = ["base (∅)", "ours (warm)"]
    # entropy
    eA = np.mean([r["entA"] for r in R]); eB = np.mean([r["entB"] for r in R])
    axes[0].bar(labels, [eA, eB], color=["gray", "tab:blue"])
    axes[0].set_title(f"step-0 entropy COLLAPSES\n{eA:.2f} → {eB:.2f}  (Δ{eB-eA:+.2f})")
    axes[0].set_ylabel("mean per-slot entropy")
    # confidence
    cA = np.mean([r["confA"] for r in R]); cB = np.mean([r["confB"] for r in R])
    axes[1].bar(labels, [cA, cB], color=["gray", "tab:green"])
    axes[1].set_title(f"step-0 confidence JUMPS\n{cA:.2f} → {cB:.2f}  (Δ{cB-cA:+.2f})")
    axes[1].set_ylabel("mean per-slot max prob"); axes[1].set_ylim(0, 1)
    # answer-token logit (the WEAK part)
    lA = np.mean([r["ans_logit_A"] for r in R]); lB = np.mean([r["ans_logit_B"] for r in R])
    axes[2].bar(labels, [lA, lB], color=["gray", "tab:orange"])
    axes[2].set_ylim(min(lA, lB) - 1.5, max(lA, lB) + 1.0)
    axes[2].set_title(f"answer-token logit barely moves\n{lA:.1f} → {lB:.1f}  (Δ{lB-lA:+.1f})")
    axes[2].set_ylabel("best-slot answer-token logit")
    fig.suptitle("Mechanism (controlled A/B at step-0, n=%d): warm-start COLLAPSES uncertainty "
                 "(sets direction), it does NOT inject the answer" % len(R), fontsize=11)
    frac = np.mean([r["frac_changed"] for r in R]) * 100
    fig.text(0.5, 0.005, f"warm-start changes the top-1 token at {frac:.0f}% of slots at step 0",
             ha="center", fontsize=9, style="italic", color="gray")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(f"{FIG}/figM_mechanism.png", dpi=140); plt.close(fig)
    print("figM")


if __name__ == "__main__":
    figM_mechanism()
    print("done")
