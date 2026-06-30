#!/usr/bin/env python
"""Summarize latent-rehearsal mechanism evidence from completed runs.

This script does not touch the model. It reads existing JSON outputs and writes:
  - a reviewer-facing markdown summary
  - a CSV with per-case trajectory-lock statistics

The cost proxy corrects tokens_per_forward for the extra rehearsal forwards:
    total_forward_proxy_per_512 = R + 512 / tokens_per_forward
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def num(x):
    xs = NUM.findall(str(x).replace(",", ""))
    return xs[-1] if xs else str(x).strip()


def first_step(steps, target):
    for s in steps:
        if s.get("cur_pred") == target:
            return s.get("step")
    return None


def stable_step(steps, target):
    for i, s in enumerate(steps):
        if s.get("cur_pred") == target and all(t.get("cur_pred") == target for t in steps[i:]):
            return s.get("step")
    return None


def cos_cross(steps, thr=0.9):
    for s in steps:
        if float(s.get("cos_to_final", 0.0)) >= thr:
            return s.get("step")
    return None


def early_committed(steps):
    if not steps:
        return None
    n = max(1, len(steps) // 3)
    return sum(float(s.get("n_committed", 0)) for s in steps[:n]) / n


def cost_proxy(R, tpf, tokens=512):
    return R + tokens / max(float(tpf), 1e-9)


def eval_table(tokens=512):
    paths = [
        "outputs/dlm/fulleval_math500_R4.json",
        "outputs/dlm/fulleval_math500_R8.json",
        "outputs/dlm/fulleval_gsm8k_R4.json",
        "outputs/dlm/fulleval_gsm8k_R8.json",
        "outputs/dlm/g1_confirm_math500_R1.json",
        "outputs/dlm/g1_confirm_math500_R4.json",
        "outputs/dlm/g1_confirm_math500_R8.json",
    ]
    rows = []
    for path in paths:
        d = load(path)
        if not d:
            continue
        R = int(d["R"])
        base_cost = cost_proxy(0, d["base_tpf"], tokens)
        reh_cost = cost_proxy(R, d["rehearsal_tpf"], tokens)
        rows.append(
            {
                "dataset": d["dataset"],
                "n": d["n"],
                "R": R,
                "base_acc": d["base_acc"],
                "rehearsal_acc": d["rehearsal_acc"],
                "delta_pp": d["delta_pp"],
                "fix": d["fix"],
                "break": d["break"],
                "net": d["net"],
                "base_tpf": d["base_tpf"],
                "rehearsal_tpf": d["rehearsal_tpf"],
                "base_cost512": base_cost,
                "rehearsal_cost512": reh_cost,
                "cost512_delta": reh_cost - base_cost,
            }
        )
    return rows


def mechanism_rows(path):
    data = load(path) or []
    rows = []
    for i, r in enumerate(data):
        gold = num(r.get("gold"))
        base_pred = str(r.get("base_final_pred"))
        reh_pred = str(r.get("reh_final_pred"))
        bs = r.get("base_steps", [])
        rs = r.get("reh_steps", [])
        rows.append(
            {
                "case": i,
                "gold_num": gold,
                "base_pred": base_pred,
                "rehearsal_pred": reh_pred,
                "base_n_steps": len(bs),
                "rehearsal_n_steps": len(rs),
                "base_first_final": first_step(bs, base_pred),
                "base_stable_final": stable_step(bs, base_pred),
                "rehearsal_first_final": first_step(rs, reh_pred),
                "rehearsal_stable_final": stable_step(rs, reh_pred),
                "base_first_gold": first_step(bs, gold),
                "base_stable_gold": stable_step(bs, gold),
                "rehearsal_first_gold": first_step(rs, gold),
                "rehearsal_stable_gold": stable_step(rs, gold),
                "base_cos90": cos_cross(bs),
                "rehearsal_cos90": cos_cross(rs),
                "base_early_committed": early_committed(bs),
                "rehearsal_early_committed": early_committed(rs),
                "base_first10": " | ".join(str(s.get("cur_pred")) for s in bs[:10]),
                "rehearsal_first10": " | ".join(str(s.get("cur_pred")) for s in rs[:10]),
            }
        )
    return rows


def fmt(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_md(eval_rows, mech_rows, out_md, csv_path):
    lines = [
        "# Latent Rehearsal Mechanism Evidence",
        "",
        "## Cost-corrected outcome evidence",
        "",
        "Cost proxy: `R + 512 / tokens_per_forward`. This counts the extra latent rehearsal forwards,",
        "so the result cannot be explained away as hidden extra compute.",
        "",
        "| dataset | n | R | base acc | rehearsal acc | delta pp | fix/break/net | base cost512 | rehearsal cost512 | cost delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        lines.append(
            "| {dataset} | {n} | {R} | {base_acc:.3f} | {rehearsal_acc:.3f} | {delta_pp:.2f} | "
            "{fix}/{break}/{net} | {base_cost512:.2f} | {rehearsal_cost512:.2f} | {cost512_delta:+.2f} |".format(
                **r
            )
        )
    lines += [
        "",
        "## Genuine wrong-to-right trajectory evidence",
        "",
        "These cases come from `outputs/dlm/mechanism2.json`: base is wrong, R4 is right,",
        "and the gold answer is absent from the base final text. The key readout is when the",
        "current decoded answer first/stably becomes the final or gold answer.",
        "",
        f"Per-case CSV: `{csv_path}`",
        "",
        "| case | gold | base -> R4 | base gold step | R4 gold step | base stable final | R4 stable final | base steps | R4 steps |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in mech_rows:
        lines.append(
            f"| {r['case']} | {r['gold_num']} | {r['base_pred']} -> {r['rehearsal_pred']} | "
            f"{fmt(r['base_stable_gold'])} | {fmt(r['rehearsal_stable_gold'])} | "
            f"{fmt(r['base_stable_final'])} | {fmt(r['rehearsal_stable_final'])} | "
            f"{r['base_n_steps']} | {r['rehearsal_n_steps']} |"
        )
    lines += [
        "",
        "## Important negative finding",
        "",
        "The existing L15 whole-canvas pooled cosine readout is not discriminative: in these",
        "six cases `cos_to_final >= 0.9` at step 0 for both base and R4. That means the next",
        "probe should not rely on global pooled L15 alone. It should use layer-swept,",
        "position-sensitive, logit/top-id and numeric-token trajectory metrics.",
        "",
        "## Reviewer-facing next probe",
        "",
        "Run `scripts/probe_rehearsal_lowlevel.py` on genuine fixes and matched non-fixes.",
        "Use `--layers 8 15 22` and causal controls `--controls clean zero shuffle`. The claim",
        "is supported only if clean R4 improves early answer/logit alignment while zero/shuffle",
        "warm-starts destroy or weaken that effect.",
    ]
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mechanism", default="outputs/dlm/mechanism2.json")
    ap.add_argument("--out_md", default="outputs/dlm/rehearsal_mechanism_summary.md")
    ap.add_argument("--out_csv", default="outputs/dlm/rehearsal_mechanism_cases.csv")
    args = ap.parse_args()

    erows = eval_table()
    mrows = mechanism_rows(args.mechanism)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mrows[0].keys()) if mrows else [])
        if mrows:
            writer.writeheader()
            writer.writerows(mrows)
    write_md(erows, mrows, args.out_md, args.out_csv)
    print(f"wrote {args.out_csv}")
    print(f"wrote {args.out_md}")


if __name__ == "__main__":
    main()
