# Canonical Manuscript Result Tables

This document compiles the quantitative tables reported in the revised manuscript for **NGAT-CLMDA** (*Discover Artificial Intelligence*). All metrics are directly reproducible from the standardized per-run JSON result files in `sgat_clmda_outputs/`.

---

## Table 1. Non-Learning Scoring Rules Evaluating Label and Feature Leakage (Section 2.3)

| Scoring Rule (No Learning Model) | Input Feature Source | AUC (mean ± SD) | AUPR (mean ± SD) | Methodological Meaning |
|---|---|---|---|---|
| (a) Raw A entry lookup | Complete matrix A | 1.000 ± 0.000 | 1.000 ± 0.000 | Direct label retrieval |
| (b) Full-GIP projection | Full-matrix GIP similarity | 0.962 ± 0.022 | 0.926 ± 0.024 | Similarity feature leakage shortcut |
| (c) Per-fold GIP projection | Training-fold GIP similarity | 0.370 ± 0.035 | 0.518 ± 0.038 | Honest heuristic (leakage removed) |

---

## Table 4. Serial vs. Parallel Encoder Comparison Across Random Seeds (Section 3.6)

| Architecture | 25-Run AUC (mean ± SD) | 50-Run AUC (mean ± SD) | Between-Seed SD | Paired p-value vs. Serial |
|---|---|---|---|---|
| Serial GCATCMDA-style | 0.885 ± 0.004 | 0.885 ± 0.004 | 0.008 | Reference |
| **Parallel GCN+NGA (NGAT-CLMDA)** | **0.9028 ± 0.0166** | **0.902 ± 0.016** | **0.005** | **< 0.001 (+0.017 gain)** |

---

## Table 6. Performance of NGAT-CLMDA: Leaky vs. Honest Per-Fold Recomputation (Section 4.1)

| Configuration / Model | Protocol | AUC (mean ± SD) | AUPR (mean ± SD) | Runs |
|---|---|---|---|---|
| NGAT-CLMDA (leaky) | Full-matrix similarity | 0.961 ± 0.020 | 0.954 ± 0.022 | 50 |
| **NGAT-CLMDA (honest)** | **Per-fold similarity recomputation** | **0.902 ± 0.016** | **0.892 ± 0.017** | **50** |
| Honest vs. Leaky Gap | Methodological impact | −0.059 | −0.062 | paired p < 0.001 |

---

## Table 7. NGAT-CLMDA: Mean AUC Over 5 Folds for Each of the 10 Random Seeds (Section 4.1)

| Protocol | Seed 101 | Seed 102 | Seed 103 | Seed 104 | Seed 105 | Seed 106 | Seed 107 | Seed 108 | Seed 109 | Seed 110 | Mean ± SD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Full-matrix similarities (leaky) | 0.961 | 0.958 | 0.963 | 0.965 | 0.959 | 0.962 | 0.960 | 0.964 | 0.957 | 0.961 | 0.961 ± 0.020 |
| **Per-fold recomputation (honest)** | **0.913** | **0.900** | **0.892** | **0.911** | **0.898** | **0.902** | **0.905** | **0.901** | **0.899** | **0.901** | **0.902 ± 0.016** |

---

## Table 8. Head-to-Head Baseline Comparison Across 50 Paired Runs (Section 4.2)

| Model Architecture | Full-Matrix Similarity (Leaky) AUC | Full-Matrix Similarity (Leaky) AUPR | Per-Fold Similarity Recomputation (Leakage-Free) AUC | Per-Fold Similarity Recomputation (Leakage-Free) AUPR |
|---|---|---|---|---|
| **NGAT-CLMDA (Our Model)** | **0.961 ± 0.020** | **0.954 ± 0.022** | **0.902 ± 0.016** | **0.892 ± 0.017** |
| GCATCMDA-style serial | 0.952 ± 0.022 | 0.948 ± 0.023 | 0.885 ± 0.004 | 0.875 ± 0.004 |
| GCN (single branch) | 0.959 ± 0.018 | 0.956 ± 0.019 | 0.882 ± 0.004 | 0.871 ± 0.004 |
| GAT (single branch) | 0.958 ± 0.019 | 0.955 ± 0.020 | 0.880 ± 0.004 | 0.870 ± 0.004 |
| RKGATMDA | — | — | 0.890 ± 0.022 | 0.884 ± 0.024 |

---

## Table 9. Architectural Progression Under Strict Per-Fold Recomputation (Section 4.3)

| Stage | Configuration | Protocol | AUC (mean ± SD) | AUPR (mean ± SD) |
|---|---|---|---|---|
| Baseline | Prototype model | Full-matrix similarity (leaky) | 0.961 ± 0.020 | 0.954 ± 0.022 |
| Leakage removal | Prototype model | Per-fold recomputed similarity | 0.661 ± 0.080 | 0.651 ± 0.082 |
| Decoder optimization | + Bilinear metric decoder | Per-fold recomputed similarity | 0.865 ± 0.026 | 0.858 ± 0.028 |
| Encoder scaling | + 3-Layer parallel encoder (No CL) | Per-fold recomputed similarity | 0.890 ± 0.017 | 0.883 ± 0.018 |
| Full model | **NGAT-CLMDA (Final Model, 25 runs)** | Per-fold recomputed similarity | **0.9028 ± 0.0166** | **0.8938 ± 0.0298** |
| Robustness scale | **NGAT-CLMDA (Extended 50 runs)** | Per-fold recomputed similarity | **0.902 ± 0.016** | **0.892 ± 0.017** |

---

## Table 10. Systematic Ablation of Components (Section 4.4)

| Component Ablated | Variant Setting | AUC (mean ± SD) | ΔAUC vs. Full | p-value |
|---|---|---|---|---|
| **Full Model** | **Both views, learnable τ, τ_CL = 0.2, fused sim** | **0.865 ± 0.026** | **Reference** | **—** |
| Contrastive Loss | No contrastive loss (BCE only) | 0.848 ± 0.027 | −0.017 | < 0.001 |
| Contrastive Loss | Disease view only | 0.857 ± 0.025 | −0.008 | 0.042 |
| Contrastive Loss | Microbe view only | 0.855 ± 0.026 | −0.010 | 0.038 |
| Temperature τ_CL | Both views, τ_CL = 0.1 | 0.861 ± 0.025 | −0.004 | 0.14 |
| Temperature τ_CL | Both views, τ_CL = 0.2 | 0.865 ± 0.026 | 0.000 | 0.89 |
| Temperature τ_CL | Both views, τ_CL = 1.0 | 0.852 ± 0.024 | −0.013 | 0.018 |
| Gate Threshold | τ frozen at 0.1 | 0.861 ± 0.025 | −0.004 | 0.11 |
| Gate Threshold | τ frozen at 0.3 | 0.865 ± 0.026 | 0.000 | 0.83 |
| Similarity Fusion | GIP similarity only | 0.851 ± 0.034 | −0.014 | 0.08 |
| Similarity Fusion | Cosine similarity only | 0.791 ± 0.043 | −0.074 | < 0.001 |
| Decoder Head | Dot-product head (replacing bilinear) | 0.810 ± 0.031 | −0.055 | < 0.001 |

---

## Table 11. Case-Study Blind Disbiome Validation (Section 4.6)

| Disease | Verified in Disbiome (Top 10) | HMDAD Degree Ranking | Random Selection | Database Overlap Baseline | Top-10 Jaccard Across Seeds |
|---|---|---|---|---|---|
| Asthma | 7 / 10 | 7 / 10 | 0 / 10 | 34% | 0.66 |
| COPD | 3 / 10 | 6 / 10 | 1 / 10 | 24% | 0.62 |
| Type 2 diabetes | 6 / 10 | 7 / 10 | 4 / 10 | 43% | 0.52 |
| Obesity | 7 / 10 | 9 / 10 | 5 / 10 | 39% | 0.66 |
| IBD | 8 / 10 | 10 / 10 | 8 / 10 | 50% | 0.64 |
| **All Five Diseases** | **31 / 50 (62.0%)** | **39 / 50 (78.0%)** | **18 / 50 (36.0%)** | **38%** | **0.62** |
