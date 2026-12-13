# NGAT-CLMDA: A Norm-Gated Graph Attention Network with Multi-View Contrastive Learning for Microbe–Disease Association Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official canonical repository (`https://github.com/ArKaarthik06/SGATCMDA`) containing all source code, deterministic exported cross-validation splits, complete raw per-run JSON logs (1,900+ neural & classical runs across 50 paired folds), one-click reproducibility scripts, publication figures, and submission manuscripts for **NGAT-CLMDA**.

---

## Key Empirical Findings (Verified Across 50 Paired Runs, Seeds 101–110)

All neural and classical experiments run on identical exported 5-fold splits (`splits/hmdad_splits_seeds_101_110.json`, 10 random seeds × 5 folds = 50 paired runs):

* **Leakage Audit**: Computing GIP/cosine similarities once from the full association matrix `A` leaks held-out labels into node features (`0.9600 ± 0.0150` AUC for NGAT-CLMDA vs. `0.8964 ± 0.0235` under strict per-fold similarity recomputation; `0.9586` vs. `0.3652` for non-learning GIP projection).
* **Prior SOTA Baselines Under Identical Splits (Table 8)**:
  * Prior deep learning SOTA replicas (`GCATCMDA`, `GATMDA`, `MADGAN`, `DBGCNMDA`) reproduce high literature scores (`0.8855–0.9620`) under full-matrix leakage, yet drop sharply (`0.5538–0.8206` AUC) under honest per-fold recomputation without LayerNorm-bilinear stabilization and masked-edge training.
  * Official `RKGATMDA` (whose codebase recomputes GIP per fold) achieves `0.8903 ± 0.0236` honest AUC (`0.9260 ± 0.0167` leaky).
  * `NGAT-CLMDA` (`0.8964 ± 0.0235` at `τ_CL = 0.5`, `N=50`; `0.8975 ± 0.0196` at `τ_CL = 0.1`, `N=25`) outperforms prior SOTA GNN replicas on honest splits.
  * Candidly, when matched single-branch `GCN` (`0.9038 ± 0.0200`), `GAT` (`0.9005 ± 0.0205`), and `Serial` (`0.9000 ± 0.0230`) encoders share the same masked-edge training and bilinear decoder—or compared against topological `NTSHMDA-RWR` (`0.9078 ± 0.0171`)—parsimonious models match or slightly outperform the 2.02M-parameter parallel encoder on 450 HMDAD links.
* **True 3-Layer Component Dissection & Statistical Rigor (Table 10)**:
  * **Drivers**: Layer-normalized bilinear decoder (`-0.0456` drop with dot decoder, permutation `p < 0.0001`) and GIP kernel similarity fusion (`-0.0952` drop with cosine-only, permutation `p < 0.0001`).
  * **Small-Graph Disease CL (Candid Result)**: Across `N=50` runs at default `τ_CL = 0.5`, contrastive learning on the 39-node disease graph yields no statistically significant improvement over BCE-only (`p = 0.2797`) or a row-shuffled disease CL control (`p = 0.9431`). Sharpening InfoNCE temperature to `τ_CL = 0.1` provides a modest gain (`+0.0035`, permutation `p = 0.0012`, `N=25`).
  * **NGA vs. Differentiable Edge Gating (DEG Fixed `0.3` / Hard `0.3` / Learnable)**: Fixed `τ = 0.3` DEG (`0.8933` clean, `0.8479` with +15% noise) and hard pruning `< 0.3` (`0.8924`) provide no accuracy or denoising gain over node-level NGA (`0.8940` clean, `0.8478` noise; `p ≥ 0.26`), while requiring +151k parameters, +67.5 MB GPU VRAM, and slower epochs.
* **Case Study Plausibility Check (Disbiome)**: Disbiome overlap is `31/50 (62.0%)` vs. `39/50 (78.0%)` for HMDAD degree popularity and `18/50 (36.0%)` random. Microbe degree correlation across `292` genera is `Spearman ρ = 0.5222` (`p = 7.85e-22`), with positive constant-degree enrichment (`44.0% vs. 31.3%` for degree `1`; `78.0% vs. 62.4%` for degree `≥ 2`).

---

## Repository Structure

```text
.
├── reproduce_all.py                   # One-click table/statistical verification (--verify-only) & full runner (--run-all)
├── export_splits.py                   # Exports deterministic 10-seed x 5-fold splits (seeds 101-110)
├── run_ablation_suite_v2.py           # Genuine 3-layer NGAT-CLMDA ablation, DEG fixed-0.3, noisy & leaky runner
├── run_sota_baselines_v2.py           # SOTA replicas (GCATCMDA, GATMDA, MADGAN, DBGCNMDA) & official RKGATMDA port
├── run_classical_fast.py              # Classical methods (NTSHMDA-RWR, KATZ, GRNMF, Item-CF)
├── benchmark_speed_memory_v2.py       # Warmed-up CPU & CUDA speed, parameter, RAM/VRAM & sparsity profiler
├── analyze_stats_v2.py                # Paired Wilcoxon, 10k sign-flip permutation tests & bootstrap CIs
├── analyze_case_study_degree.py       # Degree-bias correlation & constant-degree stratified Disbiome check
├── make_manuscript_figures_v3.py      # Regenerates publication Figures 1-8 directly from raw logs
├── sgat_clmda_framework/              # Core modular package (data, similarity, graph_builder, models, training)
├── splits/
│   └── hmdad_splits_seeds_101_110.json # Deterministic 50-split benchmark partition & negative pairs
├── sgat_clmda_outputs/
│   ├── ablation_v2_raw.json           # Complete raw logs (900 runs, 24 configurations)
│   ├── baselines_v2_raw.json          # Complete raw baseline logs (1,000 runs across 10 methods x 2 protocols)
│   ├── table1_heuristics_v2.json      # Non-learning Table 1 rules (50 runs)
│   ├── speed_memory_benchmark_v2.json # Warmed-up CPU/GPU timing & memory benchmark
│   ├── final_diagnostics.json         # Learnable tau trajectories & score distributions
│   ├── case_study_summary_final.json  # Disbiome plausibility summary
│   ├── case_studies_disbiome_final.csv
│   └── final_case_scores.npz
├── figures/                           # High-resolution publication Figures 1-8 (v3_fig*.png)
├── docs/                              # Clean manuscript, Tracked revision comparison, & Response Sheet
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
