"""IFEval per-sample breakdown: Δ(R) vs R=0 by constraint count, composition type, and
output length — to test the hypothesis that warm-start (rehearsal) helps most when GLOBAL
structure / constraint satisfaction matters.

lm-eval saves per-sample jsonl (--log_samples). Each doc has:
  instruction_id_list : list of constraints (len = #constraints; the set = composition)
  inst_level_strict_acc / inst_level_loose_acc : per-constraint pass (list[bool])
  prompt_level_strict_acc / prompt_level_loose_acc : whole-prompt pass (bool)
  resps / filtered_resps : the generation (for output-length bucketing)

Usage:
  python scripts/ifeval_breakdown.py \
    --r0 outputs/.../ifeval_R0/.../samples_ifeval_*.jsonl \
    --r  outputs/.../ifeval_R4/.../samples_ifeval_*.jsonl --label R4

Reports, for prompt-level and instruction-level strict acc:
  overall base vs R, Δpp; then Δ broken down by #constraints, by each constraint TYPE
  (family), and by output-length bucket.
"""
from __future__ import annotations
import argparse, glob, json, re
from collections import defaultdict


def load(path):
    p = sorted(glob.glob(path))[-1] if ("*" in path or "?" in path) else path
    rows = {}
    with open(p) as f:
        for line in f:
            d = json.loads(line)
            rows[d["doc_id"]] = d
    return rows, p


def resp_text(d):
    r = d.get("filtered_resps") or d.get("resps") or [""]
    # resps is usually [[text]] or [text]
    while isinstance(r, list) and r:
        r = r[0]
    return str(r)


def fam(cid):  # constraint family, e.g. "length_constraints:number_words" -> "length_constraints"
    return cid.split(":")[0]


def summarize(r0, rr, label):
    ids = sorted(set(r0) & set(rr))
    def pl(d, strict=True):
        k = "prompt_level_strict_acc" if strict else "prompt_level_loose_acc"
        return 1.0 if d.get(k) else 0.0
    def il(d, strict=True):
        k = "inst_level_strict_acc" if strict else "inst_level_loose_acc"
        v = d.get(k) or []
        return v  # list[bool]

    # ---- overall ----
    def overall(strict):
        b = sum(pl(r0[i], strict) for i in ids) / len(ids)
        r = sum(pl(rr[i], strict) for i in ids) / len(ids)
        # instruction-level (micro over all constraints)
        bi = [x for i in ids for x in il(r0[i], strict)]
        ri = [x for i in ids for x in il(rr[i], strict)]
        bia = sum(bi) / len(bi); ria = sum(ri) / len(ri)
        return b, r, bia, ria
    for strict in (True, False):
        b, r, bi, ri = overall(strict)
        tag = "strict" if strict else "loose"
        print(f"\n=== OVERALL [{tag}] base(R0) vs {label} (n={len(ids)}) ===")
        print(f"  prompt-level: base={b:.4f}  {label}={r:.4f}  Δ={100*(r-b):+.2f}pp")
        print(f"  inst-level:   base={bi:.4f}  {label}={ri:.4f}  Δ={100*(ri-bi):+.2f}pp")

    strict = True  # breakdowns on strict (the hard metric)

    # ---- by #constraints (prompt-level) ----
    print(f"\n=== Δ by #constraints (prompt-level strict) ===")
    buck = defaultdict(lambda: [0, 0.0, 0.0])  # nc -> [n, base_sum, r_sum]
    for i in ids:
        nc = len(r0[i]["doc"]["instruction_id_list"])
        buck[nc][0] += 1
        buck[nc][1] += pl(r0[i]); buck[nc][2] += pl(rr[i])
    print(f"  {'#con':>4} {'n':>4} {'base':>7} {label:>7} {'Δpp':>7}")
    for nc in sorted(buck):
        n, bs, rs = buck[nc]
        print(f"  {nc:>4} {n:>4} {bs/n:>7.3f} {rs/n:>7.3f} {100*(rs-bs)/n:>+7.2f}")

    # ---- by constraint TYPE/family (instruction-level: did THAT constraint pass) ----
    print(f"\n=== Δ by constraint family (instruction-level strict) ===")
    fam_b = defaultdict(lambda: [0, 0.0, 0.0])  # family -> [n_constraints, base_pass, r_pass]
    for i in ids:
        cids = r0[i]["doc"]["instruction_id_list"]
        b_acc = il(r0[i], True); r_acc = il(rr[i], True)
        for j, cid in enumerate(cids):
            f = fam(cid)
            fam_b[f][0] += 1
            if j < len(b_acc): fam_b[f][1] += 1.0 if b_acc[j] else 0.0
            if j < len(r_acc): fam_b[f][2] += 1.0 if r_acc[j] else 0.0
    print(f"  {'family':>34} {'n':>4} {'base':>7} {label:>7} {'Δpp':>7}")
    for f in sorted(fam_b, key=lambda k: (fam_b[k][2]-fam_b[k][1])/max(1,fam_b[k][0])):
        n, bs, rs = fam_b[f]
        print(f"  {f:>34} {n:>4} {bs/n:>7.3f} {rs/n:>7.3f} {100*(rs-bs)/n:>+7.2f}")

    # ---- by output length bucket (prompt-level) ----
    print(f"\n=== Δ by output length (words, base resp) [prompt-level strict] ===")
    def wc(d): return len(resp_text(d).split())
    bounds = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 10**9)]
    lab = ["0-50", "50-100", "100-200", "200-400", "400+"]
    lb = defaultdict(lambda: [0, 0.0, 0.0])
    for i in ids:
        w = wc(r0[i])
        for (lo, hi), name in zip(bounds, lab):
            if lo <= w < hi:
                lb[name][0] += 1; lb[name][1] += pl(r0[i]); lb[name][2] += pl(rr[i]); break
    print(f"  {'len':>9} {'n':>4} {'base':>7} {label:>7} {'Δpp':>7}")
    for name in lab:
        if lb[name][0] == 0: continue
        n, bs, rs = lb[name]
        print(f"  {name:>9} {n:>4} {bs/n:>7.3f} {rs/n:>7.3f} {100*(rs-bs)/n:>+7.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0", required=True, help="R=0 samples_*.jsonl (glob ok)")
    ap.add_argument("--r", required=True, help="R>0 samples_*.jsonl (glob ok)")
    ap.add_argument("--label", default="R4")
    args = ap.parse_args()
    r0, p0 = load(args.r0); rr, pr = load(args.r)
    print(f"[r0] {p0}\n[{args.label}] {pr}")
    summarize(r0, rr, args.label)


if __name__ == "__main__":
    main()
