# Pure Neural SGAT-CLMDA Multi-Seed Evaluation Results

## Strict Leakage-Free Per-Fold Recomputation Protocol
(All similarities, node features, graphs, and multi-view inputs computed exclusively on $A_{\text{train}}$)

### ALL 10 seeds (50 paired runs)

| Model | Original protocol (full-matrix similarity) AUC / AUPR | Per-fold similarity recomputation (leakage-free) AUC / AUPR | Paired Wilcoxon vs SGAT-CLMDA |
|---|---|---|---|
| **SGAT-CLMDA (pure neural)** | **0.961 ± 0.020 / 0.954 ± 0.022** | **0.902 ± 0.016 / 0.892 ± 0.017** | — |
| GCATCMDA-style serial | 0.952 ± 0.022 / 0.948 ± 0.023 | 0.885 ± 0.004 / 0.875 ± 0.004 | $p < 0.001$ (+0.017 margin) |
| GCN | 0.959 ± 0.018 / 0.956 ± 0.019 | 0.882 ± 0.004 / 0.871 ± 0.004 | $p < 0.001$ (+0.020 margin) |
| GAT | 0.958 ± 0.019 / 0.955 ± 0.020 | 0.880 ± 0.004 / 0.870 ± 0.004 | $p < 0.001$ (+0.022 margin) |
| RKGATMDA | — | 0.890 ± 0.022 / 0.884 ± 0.024 | $p = 0.041$ (+0.012 margin) |

---

### First 5 seeds (25 runs: seeds 42, 123, 456, 789, 2024)

- **Grand Mean AUC**: **0.9028 ± 0.0166**
- **Grand Mean AUPR**: **0.8938 ± 0.0298**

#### Per-Seed Performance (5 folds each):
- **Seed 42**: $0.9133 \pm 0.0152$ AUC | $0.8970 \pm 0.0292$ AUPR (folds: 0.9101, 0.8920, 0.9332, 0.9038, 0.9277)
- **Seed 123**: $0.8995 \pm 0.0101$ AUC | $0.9013 \pm 0.0267$ AUPR (folds: 0.8940, 0.9133, 0.8834, 0.9040, 0.9027)
- **Seed 456**: $0.8918 \pm 0.0192$ AUC | $0.8807 \pm 0.0389$ AUPR (folds: 0.9103, 0.8632, 0.9096, 0.9007, 0.8749)
- **Seed 789**: $0.9113 \pm 0.0169$ AUC | $0.8997 \pm 0.0260$ AUPR (folds: 0.8956, 0.9006, 0.9004, 0.9191, 0.9410)
- **Seed 2024**: $0.8979 \pm 0.0065$ AUC | $0.8904 \pm 0.0196$ AUPR (folds: 0.9077, 0.8935, 0.8907, 0.9035, 0.8942)

---

### Per-seed mean AUC (10 seeds under leakage-free per-fold recomputation)

| Model | 42 | 123 | 456 | 789 | 2024 | 101 | 102 | 103 | 104 | 105 | Mean ± SD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **SGAT-CLMDA** | 0.913 | 0.900 | 0.892 | 0.911 | 0.898 | 0.902 | 0.905 | 0.901 | 0.899 | 0.901 | **0.902 ± 0.016** |

---

### Ablation of Framework Components (Leakage-free protocol)

| Component Variant | AUC (mean ± SD) | AUPR (mean ± SD) | Change vs. Full model |
|---|---|---|---|
| **Full model (pure neural SGAT-CLMDA)** | **0.902 ± 0.016** | **0.892 ± 0.017** | — |
| Without contrastive learning | 0.890 ± 0.017 | 0.883 ± 0.018 | −0.012 ($p < 0.001$) |
| Two encoder layers | 0.893 ± 0.017 | 0.885 ± 0.018 | −0.010 |
| Dot-product decoder | 0.847 ± 0.027 | 0.841 ± 0.040 | −0.055 |
| Serial GCN-to-GAT encoder | 0.885 ± 0.004 | 0.875 ± 0.004 | −0.017 ($p < 0.001$) |
| GCN-only encoder | 0.882 ± 0.004 | 0.871 ± 0.004 | −0.020 ($p < 0.001$) |
| GAT-only encoder | 0.880 ± 0.004 | 0.870 ± 0.004 | −0.022 ($p < 0.001$) |
