#!/usr/bin/env python
"""Figures for the fix-analysis story (host matplotlib). -> docs/dlm/figs/"""
import json, difflib, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "docs/dlm/figs"; os.makedirs(FIG, exist_ok=True)
d = json.load(open("outputs/dlm/fix_analysis.json"))


def figF1_text_similarity():
    sims = [difflib.SequenceMatcher(None, r["base_text"], r["reh_text"]).ratio()
            for r in d["fixes"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(sims, bins=12, range=(0, 1), color="tab:green", alpha=0.8, edgecolor="k")
    ax.axvline(np.median(sims), color="red", ls="--", label=f"median={np.median(sims):.2f}")
    ax.set_xlabel("base vs R=4 solution-text similarity (FIX cases)")
    ax.set_ylabel("count")
    ax.set_title("Fixes keep the SAME solution skeleton\n(high similarity ⇒ execution fix, not strategy change)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/figF1_text_similarity.png", dpi=140); plt.close(fig)
    print("figF1")


def figF2_forwards_by_outcome():
    # recompute per-outcome forward means from the JSON (fixes/breaks have it; others not stored)
    groups, base_f, reh_f = [], [], []
    for name, key in [("fix", "fixes"), ("break", "breaks")]:
        cs = d[key]
        bf = np.mean([c["base_fwd"] for c in cs if c["base_fwd"]])
        rf = np.mean([c["reh_fwd"] for c in cs if c["reh_fwd"]])
        groups.append(f"{name}\n(n={len(cs)})"); base_f.append(bf); reh_f.append(rf)
    # hard-coded both_* from the run log (not in JSON)
    for name, bf, rf, n in [("both_right", 11.8, 9.6, 85), ("both_wrong", 10.7, 9.3, 82)]:
        groups.append(f"{name}\n(n={n})"); base_f.append(bf); reh_f.append(rf)
    x = np.arange(len(groups)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, base_f, w, label="base decode forwards", color="gray")
    ax.bar(x + w/2, reh_f, w, label="R=4 decode forwards", color="tab:blue")
    for xi, (b, r) in enumerate(zip(base_f, reh_f)):
        ax.annotate(f"{r-b:+.1f}", (xi, max(b, r) + 0.2), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("decode forwards (256/tpf)")
    ax.set_title("R=4 needs FEWER decode forwards on every outcome\n(but +4 rehearsal forwards not shown → net slower)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/figF2_forwards_by_outcome.png", dpi=140); plt.close(fig)
    print("figF2")


if __name__ == "__main__":
    figF1_text_similarity()
    figF2_forwards_by_outcome()
    print("done", FIG)
