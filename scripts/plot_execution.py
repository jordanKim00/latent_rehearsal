#!/usr/bin/env python
"""Figures for 'rehearsal = execution stabiliser' (Logic 3). Host matplotlib.

figE1_diff      : side-by-side base vs R=4 solution with COMMON text (green) and
                  DIVERGING text (red) highlighted — shows same skeleton, only the
                  execution/ending differs.
figE2_commit    : per denoising step, committed-token count for base vs R=4, marking
                  the step where the gold answer first appears (base never / late).
figE3_scatter   : fix cases on (solution similarity, answer-correct) — clustered at
                  'high similarity but base wrong'.
"""
import json, os, difflib, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["mathtext.default"] = "regular"
# disable $...$ math parsing so raw LaTeX in solutions renders literally
matplotlib.rcParams["text.parse_math"] = False

FIG = "docs/dlm/figs"; os.makedirs(FIG, exist_ok=True)
STEPS = json.load(open("outputs/dlm/fix_compare_steps.json"))
FIXAN = json.load(open("outputs/dlm/fix_analysis.json"))


def pick(substr):
    for r in STEPS:
        if substr in r["question"]:
            return r
    return STEPS[0]


def _wrap_render(ax, tokens, ops, which, y0, x_max=0.97, dy=0.035, cw=0.0092):
    x, y = 0.0, y0
    for tag, i1, i2, j1, j2 in ops:
        seg = tokens[i1:i2] if which == "a" else tokens[j1:j2]
        color = "tab:green" if tag == "equal" else "red"
        for wd in seg:
            w = cw * (len(wd) + 1)
            if x + w > x_max:
                x = 0.0; y -= dy
            ax.text(x, y, wd, color=color, fontsize=8, family="monospace",
                    transform=ax.transAxes, va="top")
            x += w
    return y


def figE1_diff():
    """Word-level diff of base vs R=4 final solutions for one clean case."""
    r = pick("arithmetic mean")
    a, b = r["base_final"].split(), r["reh_final"].split()
    sm = difflib.SequenceMatcher(None, a, b)
    fig, ax = plt.subplots(figsize=(12, 6)); ax.axis("off")
    ax.set_title(f"Same solution skeleton, only the EXECUTION/ending differs   "
                 f"(gold={r['gold']},  base={r['base_pred']}  →  R=4={r['reh_pred']})",
                 fontsize=12)
    ax.text(0.0, 0.99, "BASE (cold start)  — computes 7+2+17+10=36/4=9, then STOPS at the check:",
            fontsize=9.5, weight="bold", transform=ax.transAxes, va="top")
    y = _wrap_render(ax, a, sm.get_opcodes(), "a", 0.93)
    ax.text(0.0, y - 0.04, "OURS (R=4 warm-start)  — same work, then WRITES the final answer 17:",
            fontsize=9.5, weight="bold", transform=ax.transAxes, va="top")
    _wrap_render(ax, b, sm.get_opcodes(), "b", y - 0.10)
    ax.text(0.0, 0.02, f"green = identical to the other run    red = differs    "
            f"(overall solution similarity {sm.ratio():.2f})",
            fontsize=9, style="italic", transform=ax.transAxes, color="gray")
    fig.savefig(f"{FIG}/figE1_diff.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("figE1")


def figE2_commit():
    """Per step, does the canvas CONTAIN the correct final answer? base vs R=4, for all
    6 cases — a binary heat-strip showing R=4 reaches/holds the answer, base doesn't."""
    fig, axes = plt.subplots(len(STEPS), 1, figsize=(9, 1.05 * len(STEPS)), sharex=False)
    if len(STEPS) == 1:
        axes = [axes]
    for ax, r in zip(axes, STEPS):
        gold = str(r["gold"])
        gre = re.compile(rf"(?<!\d){re.escape(gold)}(?!\d)")
        def has_ans(steps):
            return [1 if gre.search(s["text"]) else 0 for s in steps]
        bh, rh = has_ans(r["base_steps"]), has_ans(r["reh_steps"])
        nmax = max(len(bh), len(rh))
        grid = np.full((2, nmax), np.nan)
        grid[0, :len(bh)] = bh
        grid[1, :len(rh)] = rh
        ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["base", "R=4"], fontsize=8)
        ax.set_xticks([])
        qshort = r["question"].split("?")[0][:42]
        ax.set_ylabel(f"L{r['level']}", rotation=0, labelpad=12, fontsize=8)
        ax.set_title(f"{qshort}…   gold={gold}  (base→{r['base_pred']}, R=4→{r['reh_pred']})",
                     fontsize=8, loc="left")
    axes[-1].set_xlabel("denoising step →   (green = canvas contains the correct answer)")
    fig.suptitle("Per-step: does the canvas hold the CORRECT answer?  "
                 "R=4 reaches & keeps it; base doesn't", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{FIG}/figE2_commit.png", dpi=140); plt.close(fig)
    print("figE2")


def figE3_scatter():
    sims, correct_base = [], []
    for r in FIXAN["fixes"] + FIXAN["breaks"]:
        s = difflib.SequenceMatcher(None, r["base_text"], r["reh_text"]).ratio()
        sims.append(s)
    nfix = len(FIXAN["fixes"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(sims[:nfix], np.ones(nfix) + np.random.uniform(-.08, .08, nfix),
               c="tab:green", label="FIX (base wrong → R=4 right)", alpha=0.8)
    ax.scatter(sims[nfix:], np.zeros(len(sims) - nfix) + np.random.uniform(-.08, .08, len(sims) - nfix),
               c="tab:red", label="BREAK (base right → R=4 wrong)", alpha=0.8)
    ax.axvline(np.median(sims[:nfix]), color="green", ls=":", alpha=0.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["BREAK", "FIX"])
    ax.set_xlabel("base vs R=4 solution-text similarity")
    ax.set_xlim(0, 1)
    ax.set_title("Fixes cluster at HIGH similarity\n(same solution, R=4 just executes it correctly)")
    ax.legend(fontsize=8, loc="center left"); fig.tight_layout()
    fig.savefig(f"{FIG}/figE3_scatter.png", dpi=140); plt.close(fig)
    print("figE3")


if __name__ == "__main__":
    figE1_diff()
    figE2_commit()
    figE3_scatter()
    print("done", FIG)
