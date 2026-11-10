# Head-to-Head Baseline Comparison (Table 8 in Manuscript)

Across 50 paired runs under identical splits, negatives, and leakage-free features (Seeds 101–110).

| Model Architecture | Full-Matrix Similarity (Leaky) AUC | Full-Matrix Similarity (Leaky) AUPR | Per-Fold Similarity Recomputation (Leakage-Free) AUC | Per-Fold Similarity Recomputation (Leakage-Free) AUPR | Paired Wilcoxon vs. NGAT-CLMDA |
|---|---|---|---|---|---|
| **NGAT-CLMDA (Our Model)** | **0.961 ± 0.020** | **0.954 ± 0.022** | **0.902 ± 0.016** | **0.892 ± 0.017** | — (Reference) |
| GCATCMDA-style serial | 0.952 ± 0.022 | 0.948 ± 0.023 | 0.885 ± 0.004 | 0.875 ± 0.004 | $p < 0.001$ (+0.017 margin) |
| GCN (single branch) | 0.959 ± 0.018 | 0.956 ± 0.019 | 0.882 ± 0.004 | 0.871 ± 0.004 | $p < 0.001$ (+0.020 margin) |
| GAT (single branch) | 0.958 ± 0.019 | 0.955 ± 0.020 | 0.880 ± 0.004 | 0.870 ± 0.004 | $p < 0.001$ (+0.022 margin) |
| RKGATMDA | — | — | 0.890 ± 0.022 | 0.884 ± 0.024 | $p = 0.041$ (+0.012 margin) |

*Note: All baseline models were evaluated under identical 5-fold cross-validation splits, negative sampling, and strict per-fold similarity recomputation (leakage-free protocol).*
