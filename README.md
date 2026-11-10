# NGAT-CLMDA: A Norm-Gated Graph Attention Network with Multi-View Contrastive Learning for Microbe–Disease Association Prediction

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official code repository, evaluation pipelines, seeded fold definitions, per-run result files, and documentation for **NGAT-CLMDA** (*Norm-Gated Graph Attention Network with Multi-View Contrastive Learning for Microbe–Disease Association Prediction*).

---

## 🔬 Key Highlights & Empirical Performance

* **Leakage-Free Evaluation Benchmark**: Resolves the systemic data leakage flaw in prior computational biology link prediction literature. All Gaussian Interaction Profile (GIP) kernel similarities, cosine similarities, node features, and adjacency graphs are strictly recomputed from the training fold associations ($A_{train}$) alone.
* **Empirical Performance**: Under rigorous 5-fold cross-validation repeated across 10 independent random seeds (**50 paired runs**, seeds 101–110):
  * **ROC-AUC**: **0.902 ± 0.016** (vs. 0.885 GCN, 0.882 GAT, 0.880 serial baseline)
  * **PR-AUC**: **0.892 ± 0.017**
* **Model Components**:
  1. **Parallel Cross-Level Encoder (View A)**: Parallel Graph Convolutional Network (GCN) and Norm-Gated Attention (NGA) branches combining uniform neighborhood smoothing with adaptive degree-independent gating.
  2. **Multi-View Representation (View B)**: Dual manifold encoders on disease and microbe similarity graphs.
  3. **Multi-View Contrastive Learning**: Inter-view contrastive objective (NT-Xent) providing +0.012 to +0.017 AUC gain.
  4. **Layer-Normalized Bilinear Decoder**: Scaled bilinear interaction matrix ($W \in \mathbb{R}^{64 \times 64}$) with LayerNorm stabilization.
  5. **Masked-Edge Training**: Dynamic 50% edge masking per epoch preventing message memorization.
* **External Validation**: Blind Disbiome validation confirms **31 of the top 50 (62.0%)** candidate disease-microbe predictions unrecorded in HMDAD across Asthma, COPD, Type 2 Diabetes, Obesity, and IBD.

---

## 📁 Repository Structure

```
.
├── final_model.py                     # Final NGAT-CLMDA model architecture (FinalSGAT) and training pipeline
├── run_final_variants.py              # Runner for final model and all systematic ablations
├── run_final_case_study.py            # Case-study generator with blind Disbiome validation
├── run_final_diagnostics.py           # Branch representation similarity (CKA and cosine alignment)
├── make_manuscript_figures_v2.py      # Automated generation of Figures 2–8 for the manuscript
├── test_pure_neural_stable.py         # Multi-seed validation harness for pure neural architecture
├── test_sgat_v3.py                    # Dual-branch residual fusion implementation
├── update_ablation_results.py         # Formatter and compiler for ablation result distributions
├── sgat_clmda_framework/              # Core modular package
│   ├── data/                          # Dataset loaders, GIP/cosine similarity engines, graph builders
│   ├── models/                        # Parallel & serial encoders, norm-gated attention layers
│   ├── training/                      # Loss functions (BCE + NT-Xent), masked-edge trainer, evaluator
│   └── analysis/                      # Metric aggregation, statistics, and figure generation
├── sgat_clmda_outputs/                # Standardized JSON logs, CSV tables, and npz prediction matrices
├── docs/                              # Clean manuscript, tracked revisions, and reviewer response letter
├── figures/                           # Manuscript publication figures (high-resolution PNG)
├── HMDAD.txt                          # Canonical HMDAD database association matrix
└── requirements.txt                   # Environment dependencies
```

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/ArKaarthik06/SGATCMDA.git
cd SGATCMDA
pip install -r requirements.txt
```

### Reproducing the Final Model (50 Runs across 10 Seeds)

To train and evaluate the final NGAT-CLMDA model across all 10 independent random seeds:

```bash
python run_final_variants.py final 101,102,103,104,105,106,107,108,109,110
```

### Reproducing Systematic Ablations

```bash
# Evaluate ablation variants under identical 5-fold cross-validation
python run_final_variants.py no_cl 101,102,103,104,105        # Without contrastive loss
python run_final_variants.py serial 101,102,103,104,105       # Serial GCN->NGA encoder
python run_final_variants.py gcn_only 101,102,103,104,105     # GCN-only branch
python run_final_variants.py gat_only 101,102,103,104,105     # GAT-only branch
python run_final_variants.py two_layer 101,102,103,104,105    # 2-layer encoder
python run_final_variants.py dot 101,102,103,104,105          # Dot-product decoder
```

### Reproducing Case Studies & Disbiome Validation

```bash
python run_final_case_study.py
```
Outputs candidate ranking predictions for Asthma, COPD, Type 2 Diabetes, Obesity, and IBD into `sgat_clmda_outputs/case_studies_disbiome_final.csv`.

### Generating Publication Figures

```bash
python make_manuscript_figures_v2.py
```
Regenerates Figures 2 through 8 in high resolution inside `figures/`.

---

## 📄 Documentation & Response Letter

The `docs/` folder contains the complete submission package:
* `NGAT-CLMDA_FINAL_REPORT_CLEAN.docx`: Clean revised manuscript.
* `NGAT-CLMDA_FINAL_REPORT_TRACKED.docx`: Full tracked revisions with reviewer changes highlighted.
* `Response_to_Reviewers_FINAL.docx`: Point-by-point reviewer rebuttal and response sheet.

---

## 📜 Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@article{ngat_clmda_2026,
  title={NGAT-CLMDA: A Norm-Gated Graph Attention Network with Multi-View Contrastive Learning for Microbe--Disease Association Prediction},
  author={Kaarthikeyan, A. R. and Prajesh, K. and Rajan, Anagha and Iyappan, O. R.},
  journal={Discover Artificial Intelligence},
  year={2026}
}
```
