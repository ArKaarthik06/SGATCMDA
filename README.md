# Predicting human microbe disease associations using norm gated graph attention and multi view contrastive learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official canonical repository (`https://github.com/ArKaarthik06/SGATCMDA`) containing all source code, deterministic exported cross-validation splits, complete raw per-run JSON logs (`2,050+` neural & classical runs across 50 primary paired folds and 50 unseen stability splits), one-click reproducibility scripts, publication figures, and submission manuscripts for the **NGAT-CLMDA** framework.

---

## Key Empirical Findings (Verified Across 50 Paired Runs, Seeds 101–110)

All neural and classical experiments run on identical exported 5-fold splits (`splits/hmdad_splits_seeds_101_110.json`, 10 random seeds × 5 folds = 50 paired runs):

* **Main Leakage-Free Benchmark Performance (`N = 50`)**:
  * On strict per-fold and per-masked-epoch recomputed GIP + Cosine similarity features (with RMS-scaled PreNorm-NGA avoiding post-gate LayerNorm cancellation, continuous similarity edge weights in `GCNConv`, residual branch fusion, and un-normalized full-geometry bilinear scoring, **956,367 parameters**), **NGAT-CLMDA (`full`, `τ_CL = 0.1`, initial `τ = 0.3`)** achieves **`0.9104 ± 0.0173` AUC** and **`0.9016 ± 0.0283` AUPR**, establishing a genuine generalization benchmark while exposing `+0.0698` AUC inflation under full-matrix similarity projection (`0.9802 ± 0.0080` full-matrix projection vs. `0.9104 ± 0.0173` per-fold similarity calculation; `0.9586` vs. `0.3652` for non-learning GIP projection).
* **Prior SOTA & Matched Architectural Controls Under Identical Splits (Table 8)**:
  * NGAT-CLMDA (`0.9104 ± 0.0173` AUC) **statistically significantly outperforms** all matched 3-layer encoders trained with identical weighted edges, masked edges, and full-geometry bilinear decoder: **single-branch GCN** (`0.9083 ± 0.0175`, Wilcoxon `p = 0.0213`, Perm `p = 0.0255`), **single-branch GAT** (`0.9047 ± 0.0182`, `p < 0.0001`), and **Serial GCN–NGA (`GCATCMDA`-style)** (`0.9014 ± 0.0199`, `p < 0.0001`).
  * Official public codebase ports (`NTSHMDA` `0.8923 ± 0.0196`, `RKGATMDA` `0.8903 ± 0.0236`, `GATMDA` `0.8376 ± 0.0332` per-fold / `0.9715` full-matrix) and published-specification replications (`GCATCMDA` `lr=1e-5` `0.8901 ± 0.0243` per-fold / `0.9108` full-matrix, `MADGAN` `0.8891 ± 0.0240` per-fold / `0.9236` full-matrix, `DBGCNMDA` `0.6195 ± 0.0996` per-fold / `0.9254` full-matrix) are all outperformed by **NGAT-CLMDA** on both per-fold similarity AUC (`0.9104`) and AUPR (`0.9016`; all `p < 0.0001`).
* **True 3-Layer Component Dissection & Statistical Rigor (Table 10)**:
  * **Primary Drivers**: Integrated GIP+Cosine similarity fusion (`-0.0687` drop with cosine-only, Perm `p < 0.0001`; `-0.0094` drop with GIP-only, `p = 0.0009`) together with continuous edge-weighted message passing, PreNorm-NGA residual refinement (`0.9104` vs. `0.9083` GCN-only, `p = 0.0213`), and masked-edge regularization. Note candidly that without decoder LayerNorm, a parameter-free dot-product head (`0.9139` on `N = 25`, `p = 0.0057`) slightly edges out the 4,096-parameter bilinear matrix `W`.
  * **Small-Graph Disease CL (Candid Result)**: Across `N = 50` runs, InfoNCE contrastive learning achieves `0.9104 ± 0.0173` vs. `0.9102 ± 0.0179` without CL (`p = 0.8049` Perm) and `0.9097` for row-shuffled disease CL (`p = 0.4173`), confirming candidly that 39-node InfoNCE (38 negatives per anchor) adds minimal statistical lift on HMDAD.
  * **NGA vs. Differentiable Edge Gating (DEG Fixed `0.3` / Hard `0.3` / Learnable)**: Over 25 paired runs (`101–105`), node-level NGA (`0.9111 ± 0.0158` clean, `956,367` params, `86.9 ms/ep` CUDA, `65.4 MB` VRAM) beats DEG learnable (`0.9089`, `p = 0.0528`), DEG fixed `0.3` (`0.9090`, `p = 0.0753`), and DEG hard `< 0.3` (`0.9089`, `p = 0.0442`) on clean accuracy while saving `43.1 MB` VRAM (`65.4` vs. `108.5 MB`), whereas DEG exhibits stronger +15% random edge-noise resilience (`0.8901–0.8912` vs. `0.8839`).
* **Case Study Plausibility Check (Disbiome)**: Disbiome overlap reaches **`40/50 (80.0%)`** across five diseases (**10/10 Type 2 diabetes, 9/10 Obesity, 9/10 IBD, 6/10 Asthma, 6/10 COPD**) vs. `39/50 (78.0%)` for HMDAD degree popularity and `18/50 (36.0%)` random. Microbe degree correlation across `292` genera is `Spearman ρ = 0.5996` (`p = 6.82e-30`), with clear constant-degree enrichment (`42.0% vs. 31.3%` for degree `1` singletons; `80.0% vs. 62.4%` for degree `≥ 2`).

---

## Repository Structure

```text
.
├── reproduce_all.py                   # One-click table/statistical verification (--verify-only) & full runner (--run-all)
├── final_model.py                     # Unified final 3-layer NGAT-CLMDA model & training routine
├── export_splits.py                   # Exports deterministic 10-seed x 5-fold splits (seeds 101-110)
├── run_ablation_suite_v2.py           # Genuine 3-layer NGAT-CLMDA ablation, DEG fixed-0.3, noisy & full-matrix runs
├── run_sota_baselines_v2.py           # Official GATMDA & RKGATMDA ports + GCATCMDA, MADGAN & DBGCNMDA paper replicas
├── run_classical_fast.py              # Exact official NTSHMDA.m port + KATZ, GRNMF, Item-CF
├── benchmark_speed_memory_v2.py       # Warmed-up CPU & CUDA speed, parameter, RAM/VRAM & sparsity profiler
├── analyze_stats_v2.py                # Paired Wilcoxon, 10k sign-flip permutation tests & bootstrap CIs
├── analyze_case_study_degree.py       # Degree-bias correlation & constant-degree stratified Disbiome check
├── run_cka_audit_v2.py                # Layer 1-3 Linear CKA & Cosine similarity representation audit
├── run_final_diagnostics.py           # Learnable tau trajectories & score distribution diagnostics
├── run_final_case_study.py            # Case-study scoring & Disbiome plausibility check runner
├── verify_submitted_vs_upgraded_gpu.py # Independent unseen-seed stability runs (seeds 201-210)
├── make_manuscript_figures_v3.py      # Regenerates publication Figures 1-8 directly from raw logs
├── sgat_clmda_framework/              # Core modular package (data, similarity, graph_builder, models, training)
├── splits/
│   └── hmdad_splits_seeds_101_110.json # Deterministic 50-split benchmark partition & negative pairs
├── sgat_clmda_outputs/
│   ├── ablation_v2_raw.json           # Complete raw logs (900 runs across seeds 101-110 / 101-105)
│   ├── stability_201_210_raw.json     # Independent unseen-seed stability logs (150 runs across seeds 201-210)
│   ├── baselines_v2_raw.json          # Complete raw baseline logs (1,000 runs across 10 methods x 2 protocols)
│   ├── table1_heuristics_v2.json      # Non-learning Table 1 rules (50 runs)
│   ├── speed_memory_benchmark_v2.json # Warmed-up CPU/GPU timing & memory benchmark
│   ├── cka_audit_v2.json              # Layer 1-3 Linear CKA & Cosine representation similarity audit
│   ├── final_diagnostics.json         # Learnable tau trajectories & score distributions
│   ├── case_study_summary_final.json  # Disbiome plausibility summary
│   ├── case_studies_disbiome_final.csv
│   └── final_case_scores.npz
├── figures/                           # High-resolution publication Figures 1-8 (v3_fig*.png)
├── docs/                              # Clean manuscript, Tracked comparison, Response Sheet & rendered PDF
├── HMDAD.txt                          # Canonical HMDAD dataset
└── requirements.txt
```

---

## One-Click Reproducibility

```bash
git clone https://github.com/ArKaarthik06/SGATCMDA.git
cd SGATCMDA
pip install -r requirements.txt

# 1. Verify & print all Tables 1–11 directly from raw JSON logs (takes ~2 seconds)
python reproduce_all.py --verify-only

# 2. Or re-execute the entire pipeline (GPU accelerated), regenerate Figures 1–8, and verify all tables
python reproduce_all.py --run-all
```
