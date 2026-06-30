#!/usr/bin/env python
"""Plot low-level latent rehearsal probe results.

Input: JSON from scripts/probe_rehearsal_lowlevel.py
Output:
  - per-case trajectory figures
  - aggregate CSV summary
  - short markdown report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re


def _pad(xs, n, fill=None):
    return list(xs) + [fill] * max(0, n - len(xs))


def run_sort_key(name):
    m = re.match(r"R(\d+)(?:_(.*))?$", name)
    if not m:
        return (999, name)
    control = m.group(2) or "clean"
    control_rank = {"clean": 0, "zero": 1, "shuffle": 2}.get(control, 9)
    return (int(m.group(1)), control_rank, name)


def summarize_run(item, rname, run):
    canvas = run.get("canvas") or {}
    hidden = run.get("hidden") or {}
    hidden_layers = run.get("hidden_layers") or {}
    logit_topid = run.get("logit_topid") or {}
    return {
        "idx": item["idx"],
        "level": item.get("level"),
        "R": rname,
        "control": run.get("control"),
        "ok": run.get("ok"),
        "pred": run.get("pred"),
        "gold": run.get("gold"),
        "tokens_per_forward": run.get("tokens_per_forward"),
        "n_steps": canvas.get("n_steps"),
        "last_number_changes": canvas.get("last_number_changes"),
        "last_number_stabilize_step": canvas.get("last_number_stabilize_step"),
        "hidden_settle90_step": hidden.get("hidden_settle90_step"),
        "hidden_settle95_step": hidden.get("hidden_settle95_step"),
        "layer8_settle90_step": (hidden_layers.get("layer8") or {}).get("hidden_settle90_step"),
        "layer15_settle90_step": (hidden_layers.get("layer15") or {}).get("hidden_settle90_step"),
        "layer22_settle90_step": (hidden_layers.get("layer22") or {}).get("hidden_settle90_step"),
        "topid_settle90_step": logit_topid.get("logit_topid_settle90_step"),
        "warm_to_final_agree": run.get("warm_to_final_agree"),
        "final_agree_first": (canvas.get("draft_to_final_agree") or [None])[0],
        "final_agree_mid": (
            (canvas.get("draft_to_final_agree") or [None])[
                len(canvas.get("draft_to_final_agree") or [None]) // 2
            ]
        ),
        "final_agree_last": (canvas.get("draft_to_final_agree") or [None])[-1],
        "tail64_agree_first": (canvas.get("draft_to_final_tail64_agree") or [None])[0],
        "tail64_agree_mid": (
            (canvas.get("draft_to_final_tail64_agree") or [None])[
                len(canvas.get("draft_to_final_tail64_agree") or [None]) // 2
            ]
        ),
        "topid_agree_first": (logit_topid.get("logit_topid_to_final_agree") or [None])[0],
        "topid_agree_mid": (
            (logit_topid.get("logit_topid_to_final_agree") or [None])[
                len(logit_topid.get("logit_topid_to_final_agree") or [None]) // 2
            ]
        ),
        "numeric_change_mean": (
            sum(canvas.get("numeric_change_frac") or []) / len(canvas.get("numeric_change_frac") or [1])
            if canvas.get("numeric_change_frac")
            else None
        ),
        "token_change_mean": (
            sum(canvas.get("token_change_frac") or []) / len(canvas.get("token_change_frac") or [1])
            if canvas.get("token_change_frac")
            else None
        ),
        "conf_mean_last": (run.get("conf_mean") or [None])[-1],
        "margin_mean_last": (run.get("margin_mean") or [None])[-1],
    }


def fmt(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="outputs/dlm/rehearsal_lowlevel.json")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    data = json.load(open(args.inp))
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.inp), "rehearsal_lowlevel_figs")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for item in data.get("items", []):
        for rname, run in item.get("runs", {}).items():
            rows.append(summarize_run(item, rname, run))

    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            w.writeheader()
            w.writerows(rows)

    md = []
    md.append("# Rehearsal Low-Level Probe")
    md.append("")
    md.append(f"- input: `{args.inp}`")
    md.append(f"- items: {len(data.get('items', []))}")
    md.append(f"- summary_csv: `{csv_path}`")
    md.append("")
    if rows:
        md.append("| idx | run | ok | pred | steps | last # changes | # stabilize | mid canvas agree | mid topid agree | warm-final agree |")
        md.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            md.append(
                f"| {r['idx']} | {r['R']} | {r['ok']} | {r['pred']} | {fmt(r['n_steps'], 0)} | "
                f"{fmt(r['last_number_changes'], 0)} | {fmt(r['last_number_stabilize_step'], 0)} | "
                f"{fmt(r['final_agree_mid'])} | {fmt(r['topid_agree_mid'])} | {fmt(r['warm_to_final_agree'])} |"
            )
        md.append("")

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        for item in data.get("items", []):
            runs = item.get("runs", {})
            names = sorted(runs.keys(), key=run_sort_key)
            metrics = [
                ("draft_to_final_agree", "canvas", "draft-to-final token agreement"),
                ("draft_to_final_tail64_agree", "canvas", "tail-64 draft-to-final agreement"),
                ("numeric_change_frac", "canvas", "numeric token change fraction"),
                ("logit_topid_to_final_agree", "logit_topid", "logit top-id agreement to final"),
                ("hidden_cos_to_final", "hidden", "decoder.norm hidden cosine to final"),
                ("conf_mean", None, "mean top1 confidence"),
                ("margin_mean", None, "mean top1-top2 margin"),
            ]
            fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 12), sharex=False)
            fig.suptitle(
                f"{data.get('cfg', {}).get('dataset')} #{item['idx']} level={item.get('level')} "
                f"gold={item.get('answer')}",
                fontsize=11,
            )
            for ax, (key, group, title) in zip(axes, metrics):
                for name in names:
                    run = runs[name]
                    if group == "canvas":
                        ys = (run.get("canvas") or {}).get(key) or []
                    elif group == "hidden":
                        ys = (run.get("hidden") or {}).get(key) or []
                    elif group == "logit_topid":
                        ys = (run.get("logit_topid") or {}).get(key) or []
                    else:
                        ys = run.get(key) or []
                    if ys:
                        ax.plot(range(len(ys)), ys, marker=".", label=f"{name} ok={run.get('ok')}")
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
            axes[-1].set_xlabel("denoising / hook step")
            fig.tight_layout()
            fig_path = os.path.join(out_dir, f"case_{item['idx']}.png")
            fig.savefig(fig_path, dpi=180)
            plt.close(fig)
            md.append(f"- case {item['idx']}: `{fig_path}`")

        # aggregate bar: answer instability and hidden settle
        if rows:
            labels = [f"{r['idx']}:{r['R']}" for r in rows]
            vals = [r["last_number_changes"] or 0 for r in rows]
            plt.figure(figsize=(max(8, len(labels) * 0.35), 3.5))
            plt.bar(range(len(vals)), vals)
            plt.xticks(range(len(vals)), labels, rotation=75, ha="right", fontsize=8)
            plt.ylabel("last-number changes")
            plt.tight_layout()
            p = os.path.join(out_dir, "last_number_changes.png")
            plt.savefig(p, dpi=180)
            plt.close()
            md.append(f"- aggregate last-number changes: `{p}`")

    except Exception as e:
        md.append(f"- plotting skipped: {type(e).__name__}: {e}")

    md_path = os.path.join(out_dir, "REPORT.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md))
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
