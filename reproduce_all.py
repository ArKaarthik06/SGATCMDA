"""One-click reproducibility and verification script for NGAT-CLMDA (Reviewer 4 Concern 5).

Usage:
    python reproduce_all.py --verify-only   # Verify & print all Tables 1-11 from raw logs
    python reproduce_all.py --run-all       # Execute full GPU/CPU suite, figures & verify
"""
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from analyze_stats_v2 import compare_variants, paired_permutation_test

O = "sgat_clmda_outputs/"


def _fmt_row(vals, col_key="auc"):
    arr = np.array([v[col_key] for v in vals])
    return float(arr.mean()), float(arr.std()), len(arr)


def print_all_tables():
    abl = json.load(open(O + "ablation_v2_raw.json"))
    base = json.load(open(O + "baselines_v2_raw.json")) if os.path.exists(O + "baselines_v2_raw.json") else {}
    t1 = json.load(open(O + "table1_heuristics_v2.json")) if os.path.exists(O + "table1_heuristics_v2.json") else {}
    spd = json.load(open(O + "speed_memory_benchmark_v2.json")) if os.path.exists(O + "speed_memory_benchmark_v2.json") else {}
    cs = json.load(open(O + "case_study_summary_final.json")) if os.path.exists(O + "case_study_summary_final.json") else {}

    S10 = list(range(101, 111))
    S5 = list(range(101, 106))

    print("=" * 95)
    print("TABLE 1: Non-Learning Scoring Rules (50 Paired Runs, Seeds 101-110)")
    print("=" * 95)
    for k, label in [
        ("heur_a_raw_A", "(a) Raw A entry lookup (full A)"),
        ("heur_b_full_GIP", "(b) Full-GIP projection (full-matrix GIP)"),
        ("heur_c_fold_GIP", "(c) Per-fold GIP projection (A_train only)"),
        ("pop_degree", "Microbe popularity (A_train degree)"),
        ("random", "Uniform random baseline"),
    ]:
        if k in t1:
            r = t1[k]
            print(f"{label:42s} | AUC={r['auc']:.4f} +/- {r['auc_sd']:.4f} | AUPR={r['aupr']:.4f} +/- {r['aupr_sd']:.4f} (n={r['n']})")

    print("\n" + "=" * 95)
    print("TABLES 2 & 3: NGA vs Differentiable Edge Gating (DEG Fixed 0.3, Hard 0.3, Learnable; N=25)")
    print("=" * 95)
    gating_vars = ["full", "tau_frozen_0.3", "deg_learnable", "deg_fixed_0.3", "deg_hard_0.3"]
    nga_ns_keys = [f"full|{s}|{f}" for s in S5 for f in range(5) if f"full|{s}|{f}" in abl]
    nga_noisy = np.array([abl[k]["auc_noisy"] for k in nga_ns_keys])
    for var, n, ma, sa, mp, sp_, diff, wp, pp, ci in compare_variants(abl, "full", gating_vars, seeds=S5):
        keys = [f"{var}|{s}|{f}" for s in S5 for f in range(5) if f"{var}|{s}|{f}" in abl]
        noisy = [abl[k]["auc_noisy"] for k in keys if abl[k].get("auc_noisy") is not None]
        spar = np.mean([abl[k]["edge_sparsity_pct"] for k in keys])
        par = abl[keys[0]]["params"]
        ms = np.mean([abl[k]["ms_per_epoch"] for k in keys])
        ns = f"{np.mean(noisy):.4f} +/- {np.std(noisy):.4f}" if noisy else "n/a"
        pp_s = "—" if pp is None else f"{pp:.4f}"
        np_s = "—" if var == "full" or not noisy else f"{paired_permutation_test(np.array(noisy), nga_noisy)[1]:.4f}"
        print(f"{var:16s} | n={n:2d} | Clean={ma:.4f}+/-{sa:.4f} | Noisy(+15%)={ns:17s} | Params={par:,} | Spar(<0.5)={spar:5.1f}% | CleanP={pp_s} | NoisyP={np_s}")

    print("\n" + "=" * 95)
    print("TABLES 4, 6 & 9: Core Architecture Comparison (10 Seeds = 50 Runs & 5 Seeds = 25 Runs)")
    print("=" * 95)
    for tag, seeds in [("25-run (101-105)", S5), ("50-run (101-110)", S10)]:
        print(f"--- {tag} ---")
        for var, n, ma, sa, mp, sp_, diff, wp, pp, ci in compare_variants(abl, "serial", ["serial", "full", "gcn_only", "gat_only"], seeds=seeds):
            pp_s = "Ref" if pp is None else f"{pp:.4f}"
            wp_s = "Ref" if wp is None else f"{wp:.4f}"
            print(f"  {var:12s} | n={n:2d} | AUC={ma:.4f} +/- {sa:.4f} | AUPR={mp:.4f} +/- {sp_:.4f} | vs serial: Delta={diff:+.4f} Wilc p={wp_s} Perm p={pp_s}")

    print("\n" + "=" * 95)
    print("TABLE 7: Per-Seed Mean AUC of NGAT-CLMDA (5 Folds per Seed, Per-Fold Similarity vs Full-Matrix Projection)")
    print("=" * 95)
    for label, var in [("Per-fold similarity calculation", "full"), ("Full-matrix similarity projection", "full_leaky")]:
        means = []
        for s in S10:
            vals = [abl[f"{var}|{s}|{f}"]["auc"] for f in range(5) if f"{var}|{s}|{f}" in abl]
            means.append(f"{s}:{np.mean(vals):.4f}" if len(vals) == 5 else f"{s}:n/a")
        all_v = [abl[f"{var}|{s}|{f}"]["auc"] for s in S10 for f in range(5) if f"{var}|{s}|{f}" in abl]
        print(f"{label:35s} | " + " ".join(means) + f" | Overall={np.mean(all_v):.4f} +/- {np.std(all_v):.4f} (n={len(all_v)})")

    print("\n" + "=" * 95)
    print("TABLE 8: Expanded Head-to-Head Baseline Comparison (Full-Matrix Projection vs Per-Fold Similarity)")
    print("=" * 95)
    for var_h, var_l, name in [
        ("full", "full_leaky", "NGAT-CLMDA (Our Model)"),
        ("serial", "serial_leaky", "Serial GCN-NGA (GCAT-style)"),
        ("gcn_only", "gcn_only_leaky", "GCN (single-branch)"),
        ("gat_only", "gat_only_leaky", "GAT (single-branch)"),
    ]:
        vh = [abl[f"{var_h}|{s}|{f}"] for s in S10 for f in range(5) if f"{var_h}|{s}|{f}" in abl]
        vl = [abl[f"{var_l}|{s}|{f}"] for s in S10 for f in range(5) if f"{var_l}|{s}|{f}" in abl]
        h_s = f"{np.mean([x['auc'] for x in vh]):.4f}+/-{np.std([x['auc'] for x in vh]):.4f} (AUPR {np.mean([x['aupr'] for x in vh]):.4f}, n={len(vh)})" if vh else "pending"
        l_s = f"{np.mean([x['auc'] for x in vl]):.4f}+/-{np.std([x['auc'] for x in vl]):.4f} (AUPR {np.mean([x['aupr'] for x in vl]):.4f}, n={len(vl)})" if vl else "pending"
        print(f"{name:28s} | Full-Matrix: {l_s:38s} | Per-Fold: {h_s}")

    base_methods = sorted({k.split("|")[0] for k in base})
    for bm in base_methods:
        vh = [v for k, v in base.items() if k.startswith(f"{bm}|honest|")]
        vl = [v for k, v in base.items() if k.startswith(f"{bm}|leaky|")]
        h_s = f"{np.mean([x['auc'] for x in vh]):.4f}+/-{np.std([x['auc'] for x in vh]):.4f} (AUPR {np.mean([x['aupr'] for x in vh]):.4f}, n={len(vh)})" if vh else "pending"
        l_s = f"{np.mean([x['auc'] for x in vl]):.4f}+/-{np.std([x['auc'] for x in vl]):.4f} (AUPR {np.mean([x['aupr'] for x in vl]):.4f}, n={len(vl)})" if vl else "pending"
        print(f"{bm:28s} | Full-Matrix: {l_s:38s} | Per-Fold: {h_s}")

    print("\n" + "=" * 95)
    print("TABLE 10: Systematic Ablation on Final 3-Layer NGAT-CLMDA")
    print("=" * 95)
    for label, vars_list, seeds in [
        ("Core & CL (N=50, Seeds 101-110)", ["full", "no_cl", "disease_only", "microbe_only", "disease_shuffled", "serial", "gcn_only", "gat_only"], S10),
        ("Extended Variants (N=25, Seeds 101-105)", ["full", "tau_cl_0.2", "tau_cl_0.5", "tau_cl_1.0", "tau_frozen_0.1", "tau_frozen_0.3", "sim_gip_only", "sim_cosine_only", "two_layer", "dot_decoder", "deg_learnable", "deg_fixed_0.3", "deg_hard_0.3"], S5),
    ]:
        print(f"--- {label} ---")
        for var, n, ma, sa, mp, sp_, diff, wp, pp, ci in compare_variants(abl, "full", vars_list, seeds=seeds):
            wp_s = "—" if wp is None else f"{wp:.4f}"
            pp_s = "—" if pp is None else f"{pp:.4f}"
            print(f"  {var:18s} | n={n:2d} | AUC={ma:.4f} +/- {sa:.4f} | AUPR={mp:.4f} | Delta={diff:+.4f} | Wilc p={wp_s:6s} | Perm p={pp_s}")

    if spd:
        print("\n" + "=" * 95)
        print("TABLE 5: Warmed-Up Speed, Parameters, and Memory Profile")
        print("=" * 95)
        for k, r in spd.items():
            print(f"{k:36s} | Params={r['params']:,} | {r['ms_per_epoch']:6.2f} ms/ep | RSS={r['rss_mb']} MB | VRAM={r['vram_mb']} MB | Spar(<0.5)={r['sparsity_lt_0.5']}% (<0.3)={r['sparsity_lt_0.3']}%")

    if cs:
        print("\n" + "=" * 95)
        print("TABLE 11: Case-Study Plausibility Check (Disbiome)")
        print("=" * 95)
        tot_v, tot_p, tot_r = 0, 0, 0
        for dis, r in cs.items():
            tot_v += r["top10_validated"]
            tot_p += r["popularity_top10_validated"]
            tot_r += r["random10_validated"]
            print(f"{dis:34s} | Disb={r['top10_validated']}/10 | Pop={r['popularity_top10_validated']}/10 | Rnd={r['random10_validated']}/10 | Base={r['pool_base_rate']*100:.1f}% | Jaccard={r['top10_seed_stability_jaccard_mean']:.2f}")
        print(f"TOTAL (All 5 Diseases)             | Disb={tot_v}/50 ({tot_v*2:.1f}%) | Pop={tot_p}/50 ({tot_p*2:.1f}%) | Rnd={tot_r}/50 ({tot_r*2:.1f}%)")

    stab_path = O + "stability_201_210_raw.json"
    if os.path.exists(stab_path):
        stab = json.load(open(stab_path))
        S20 = list(range(201, 211))
        print("\n" + "=" * 95)
        print("STABILITY ANALYSIS: Independent Test Seeds (201-210, N=50) & Pooled 100-Run Evaluation")
        print("=" * 95)
        for v in ["full", "disease_only", "no_cl"]:
            a1 = np.array([abl[f"{v}|{s}|{f}"]["auc"] for s in S10 for f in range(5)])
            a2 = np.array([stab[f"{v}|{s}|{f}"]["auc"] for s in S20 for f in range(5)])
            pool = np.r_[a1, a2]
            print(f"  {v:14s} | 101-110={a1.mean():.4f}+/-{a1.std():.4f} | 201-210={a2.mean():.4f}+/-{a2.std():.4f} | Pooled(100)={pool.mean():.4f}+/-{pool.std():.4f}")


def run_all():
    py = sys.executable
    cmds = [
        [py, "export_splits.py"],
        [py, "run_ablation_suite_v2.py", "--variants", "full,no_cl,disease_only,microbe_only,disease_shuffled,serial,gcn_only,gat_only,full_leaky,serial_leaky,gcn_only_leaky,gat_only_leaky", "--seeds", "101,102,103,104,105,106,107,108,109,110", "--workers", "4"],
        [py, "run_ablation_suite_v2.py", "--variants", "tau_cl_0.2,tau_cl_0.5,tau_cl_1.0,tau_frozen_0.1,tau_frozen_0.3,sim_gip_only,sim_cosine_only,two_layer,dot_decoder,deg_learnable,deg_fixed_0.3,deg_hard_0.3", "--seeds", "101,102,103,104,105", "--workers", "4"],
        [py, "run_classical_fast.py"],
        [py, "run_sota_baselines_v2.py", "--methods", "gcatcmda_lr1e5,gcatcmda_lr1e3,gatmda,madgan,dbgcnmda,rkgatmda", "--protocols", "honest,leaky", "--seeds", "101,102,103,104,105,106,107,108,109,110", "--workers", "4"],
        [py, "benchmark_speed_memory_v2.py"],
        [py, "make_manuscript_figures_v3.py"],
    ]
    for c in cmds:
        print(">>>", " ".join(c), flush=True)
        subprocess.check_call(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="Print all tables from raw JSON/CSV logs")
    ap.add_argument("--run-all", action="store_true", help="Execute full reproducibility pipeline")
    args = ap.parse_args()
    if args.run_all:
        run_all()
    print_all_tables()
