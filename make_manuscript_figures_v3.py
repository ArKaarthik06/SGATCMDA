"""Publication Figures 1-8 (v3) generated directly from genuine raw JSON/CSV/NPZ experimental logs."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

O = "sgat_clmda_outputs/"
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"orig": "#c8553d", "fold": "#2a6f97", "grey": "#6c757d", "hit": "#2a9d8f", "accent": "#e9c46a"}


def _load(name):
    return json.load(open(O + name))


def _arr(raw, var, seeds):
    vals = []
    for s in seeds:
        for f in range(5):
            k = f"{var}|{s}|{f}"
            if k in raw:
                vals.append([raw[k]["auc"], raw[k]["aupr"]])
    return np.array(vals)


def main():
    abl = _load("ablation_v2_raw.json")
    t1 = _load("table1_heuristics_v2.json")
    base = _load("baselines_v2_raw.json") if os.path.exists(O + "baselines_v2_raw.json") else {}
    S10 = list(range(101, 111))
    S5 = list(range(101, 106))

    # Fig. 1: Per-seed AUC (seeds 101-110) Per-Fold Similarity Calculation vs Full-Matrix Projection
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(S10))
    pf = [np.mean([abl[f"full|{s}|{f}"]["auc"] for f in range(5)]) for s in S10]
    ax.plot(x, pf, "s-", c=C["fold"], label=f"Per-fold similarity calculation (10 seeds), mean {np.mean(pf):.3f}")
    lk_seeds = [s for s in S10 if all(f"full_leaky|{s}|{f}" in abl for f in range(5))]
    if lk_seeds:
        lk = [np.mean([abl[f"full_leaky|{s}|{f}"]["auc"] for f in range(5)]) for s in lk_seeds]
        ax.plot(np.arange(len(lk_seeds)), lk, "o-", c=C["orig"],
                label=f"Full-matrix similarity projection ({len(lk_seeds)} seeds), mean {np.mean(lk):.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(S10)
    ax.set_xlabel("Random seed")
    ax.set_ylabel("AUC (mean of five folds)")
    ax.set_ylim(0.85, 1.005)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    plt.tight_layout()
    plt.savefig("figures/v3_fig1_per_seed.png", dpi=200)
    plt.close()

    # Fig. 2: Model Comparison (NGAT-CLMDA vs matched & SOTA baselines, Full-Matrix Projection vs Per-Fold Similarity)
    models = []
    for label, kind, key in [
        ("NGAT-CLMDA", "abl", ("full", "full_leaky")),
        ("Serial (GCAT-style)", "abl", ("serial", "serial_leaky")),
        ("GCN-only", "abl", ("gcn_only", "gcn_only_leaky")),
        ("GAT-only", "abl", ("gat_only", "gat_only_leaky")),
        ("GCATCMDA (lr=1e-5)", "base", "gcatcmda_lr1e5"),
        ("MADGAN", "base", "madgan"),
        ("GATMDA", "base", "gatmda"),
        ("DBGCNMDA", "base", "dbgcnmda"),
        ("RKGATMDA", "base", "rkgatmda"),
        ("NTSHMDA", "base", "ntshmda_rwr"),
    ]:
        if kind == "abl":
            hv = _arr(abl, key[0], S10)
            lv = _arr(abl, key[1], S10)
        else:
            hv = np.array([[base[k]["auc"], base[k]["aupr"]] for k in base if k.startswith(f"{key}|honest|")])
            lv = np.array([[base[k]["auc"], base[k]["aupr"]] for k in base if k.startswith(f"{key}|leaky|")])
        if len(hv) > 0 and len(lv) > 0:
            models.append((label, hv, lv))

    if models:
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
        xs = np.arange(len(models))
        w = 0.38
        for ax, idx, lab in zip(axs, (0, 1), ("AUC", "AUPR")):
            ax.bar(xs - w / 2, [m[2][:, idx].mean() for m in models], w,
                   yerr=[m[2][:, idx].std() for m in models], capsize=2, color=C["orig"], label="Full-matrix similarity projection")
            ax.bar(xs + w / 2, [m[1][:, idx].mean() for m in models], w,
                   yerr=[m[1][:, idx].std() for m in models], capsize=2, color=C["fold"], label="Per-fold similarity calculation")
            ax.set_xticks(xs)
            ax.set_xticklabels([m[0] for m in models], rotation=30, ha="right", fontsize=7.5)
            ax.set_ylim(0.50, 1.05)
            ax.set_ylabel(lab)
            ax.set_title(f'({"ab"[idx]})', loc="left", fontsize=9)
        axs[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.06), ncol=2)
        plt.tight_layout()
        plt.savefig("figures/v3_fig2_models.png", dpi=200)
        plt.close()

    # Fig. 3: Non-learning heuristic scoring rules vs NGAT-CLMDA (50 runs, seeds 101-110)
    full_h = _arr(abl, "full", S10)
    full_l = _arr(abl, "full_leaky", S10)
    probes = [
        ("Raw A lookup\n(full A)", t1["heur_a_raw_A"]["auc"], t1["heur_a_raw_A"]["auc_sd"], C["orig"]),
        ("Full-GIP\n(full-matrix proj.)", t1["heur_b_full_GIP"]["auc"], t1["heur_b_full_GIP"]["auc_sd"], C["orig"]),
        ("Per-fold GIP\n(per-fold sim.)", t1["heur_c_fold_GIP"]["auc"], t1["heur_c_fold_GIP"]["auc_sd"], C["grey"]),
    ]
    if len(full_l) > 0:
        probes.append(("NGAT-CLMDA\n(full-matrix proj.)", full_l[:, 0].mean(), full_l[:, 0].std(), C["orig"]))
    probes.append(("NGAT-CLMDA\n(per-fold sim.)", full_h[:, 0].mean(), full_h[:, 0].std(), C["fold"]))
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    xp = np.arange(len(probes))
    bars = ax.bar(xp, [p[1] for p in probes], yerr=[p[2] for p in probes], capsize=3,
                  color=[p[3] for p in probes], width=0.55)
    for b, p in zip(bars, probes):
        ax.text(b.get_x() + b.get_width() / 2, p[1] + p[2] + 0.018, f"{p[1]:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, ls=":", c=C["grey"])
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in probes], fontsize=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("AUC (mean ± SD, 50 runs)")
    plt.tight_layout()
    plt.savefig("figures/v3_fig3_probes.png", dpi=200)
    plt.close()

    # Fig. 4: Systematic Ablation Study on Final 3-Layer Model
    abl_items = [
        ("NGAT-CLMDA (Full, τ_CL=0.1)", "full", S10),
        ("NGAT-CLMDA (τ_CL=0.2)", "tau_cl_0.2", S5),
        ("NGAT-CLMDA (τ_CL=0.5)", "tau_cl_0.5", S5),
        ("No contrastive loss (BCE only)", "no_cl", S10),
        ("Disease CL only (39 nodes)", "disease_only", S10),
        ("Microbe CL only (292 nodes)", "microbe_only", S10),
        ("Shuffled Disease CL control", "disease_shuffled", S10),
        ("Frozen NGA gate (τ=0.3)", "tau_frozen_0.3", S5),
        ("DEG (fixed τ=0.3)", "deg_fixed_0.3", S5),
        ("DEG (learnable τ)", "deg_learnable", S5),
        ("Two encoder layers", "two_layer", S5),
        ("GIP similarity only", "sim_gip_only", S5),
        ("Serial GCN->NGA encoder", "serial", S10),
        ("GCN-only encoder", "gcn_only", S10),
        ("GAT-only encoder", "gat_only", S10),
        ("Dot-product decoder", "dot_decoder", S5),
        ("Cosine similarity only", "sim_cosine_only", S5),
    ]
    abl_data = [(lab, _arr(abl, key, s)) for lab, key, s in abl_items]
    abl_data = [(lab, arr) for lab, arr in abl_data if len(arr) > 0]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    y = np.arange(len(abl_data))[::-1]
    cols = [C["fold"] if "Full" in n else (C["hit"] if "τ_CL=" in n else C["grey"]) for n, _ in abl_data]
    ax.barh(y, [a[:, 0].mean() for _, a in abl_data], xerr=[a[:, 0].std() for _, a in abl_data],
            color=cols, capsize=2, height=0.68)
    ref = _arr(abl, "full", S10)[:, 0].mean()
    ax.axvline(ref, ls=":", c=C["orig"])
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in abl_data], fontsize=8)
    ax.set_xlim(0.75, 0.94)
    ax.set_xlabel("AUC (mean ± SD, per-fold similarity calculation)")
    plt.tight_layout()
    plt.savefig("figures/v3_fig4_ablation.png", dpi=200)
    plt.close()

    # Fig. 5: tau trajectory (final_diagnostics.json)
    D = _load("final_diagnostics.json")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for f, t in D["tau_traj"].items():
        axs[0].plot(range(1, len(t) + 1), t, label=f"Fold {int(f) + 1}")
    axs[0].axhline(0.3, ls=":", c=C["grey"])
    axs[0].set_xlabel("Training epoch")
    axs[0].set_ylabel("Mean τ")
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("(a)", loc="left")
    ft = [D["final_tau"][str(k)] for k in range(5)]
    axs[1].bar(range(1, 6), ft, color=C["fold"])
    axs[1].axhline(0.3, ls=":", c=C["grey"], label="Initial τ = 0.3")
    axs[1].set_xlabel("Fold")
    axs[1].set_ylabel("Final τ")
    axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_title("(b)", loc="left")
    for i, v in enumerate(ft):
        axs[1].text(i + 1, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    plt.tight_layout()
    plt.savefig("figures/v3_fig5_tau.png", dpi=200)
    plt.close()

    # Fig. 6 & Fig. 7: Case study & Global microbes
    cs = pd.read_csv(O + "case_studies_disbiome_final.csv")
    dis = list(dict.fromkeys(cs.Disease))
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.2))
    for k, (ax, d) in enumerate(zip(axs, dis)):
        s = cs[cs.Disease == d].sort_values("Rank")
        cols = [C["hit"] if b else C["fold"] for b in s.Disbiome_Genus_Match]
        ax.barh(range(10)[::-1], s.MeanScore, color=cols)
        ax.set_yticks(range(10)[::-1])
        ax.set_yticklabels(s.Microbe, fontsize=6.5)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Mean predicted score", fontsize=7)
        ax.set_title(f'({"abcde"[k]}) {d.replace("Inflammatory bowel disease(IBD)", "IBD")}', fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig("figures/v3_fig6_top10.png", dpi=200)
    plt.close()

    Z = np.load(O + "final_case_scores.npz", allow_pickle=True)
    order = np.argsort(-Z["micro_mean"])[:20]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sc = ax.scatter(Z["micro_mean"][order][::-1], range(20), c=Z["deg"][order][::-1], cmap="YlOrRd", s=70, vmin=0)
    for i, m in enumerate(order[::-1]):
        ax.plot([0.5, Z["micro_mean"][m]], [i, i], c="#cccccc", zorder=0)
    ax.set_yticks(range(20))
    ax.set_yticklabels([f'{20 - i}. {Z["names"][m]}' for i, m in enumerate(order[::-1])], fontsize=7.5)
    ax.set_xlabel("Mean predicted score over unrecorded pairs")
    plt.colorbar(sc, label="Known associations in HMDAD")
    plt.tight_layout()
    plt.savefig("figures/v3_fig7_top20.png", dpi=200)
    plt.close()

    # Fig. 8: Held-out vs unrecorded scores
    pos, neg = np.array(D["test_pos"]), np.array(D["test_neg"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    bins = np.linspace(0, 1, 26)
    axs[0].hist(neg, bins, alpha=0.7, color=C["fold"], label=f"Unrecorded (n={len(neg)})", density=True)
    axs[0].hist(pos, bins, alpha=0.7, color=C["orig"], label=f"Held-out associations (n={len(pos)})", density=True)
    axs[0].set_xlabel("Predicted score")
    axs[0].set_ylabel("Density")
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("(a)", loc="left")
    axs[1].boxplot([neg, pos], tick_labels=["Unrecorded", "Held-out"], showfliers=True)
    axs[1].set_ylabel("Predicted score")
    axs[1].set_title("(b)", loc="left")
    plt.tight_layout()
    plt.savefig("figures/v3_fig8_scores.png", dpi=200)
    plt.close()
    print("Generated figures/v3_fig1..fig8 successfully.", flush=True)


if __name__ == "__main__":
    main()
