# SGAT-CLMDA: Sparse Graph Attention Network with Contrastive Learning for Microbe-Disease Association Prediction

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.4+-3C2179.svg)](https://pyg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Peer Review](https://img.shields.io/badge/Journal-Discover_Artificial_Intelligence-blue.svg)](https://link.springer.com/journal/44163)

Official implementation and microservice codebase for:
> **"SGAT-CLMDA: A Hybrid Sparse Graph Attention Network with Contrastive Learning for Microbe-Disease Association Prediction"**  
> *Kaarthikeyan A. R. and Prajesh K.*  
> Submitted to **Discover Artificial Intelligence** (Springer Nature).

---

## 🌟 Key Features & Methodological Advancements

1. **Strictly Leakage-Free Evaluation Protocol (Reviewer Comment 1 & 2):**
   - Recomputes all Gaussian Interaction Profile (GIP) kernel, Cosine, and Integrated similarities strictly per fold on $A_{\text{train}}$.
   - Eliminates feature-level data leakage that artificially inflated published models (MADGAN, DBGCNMDA) to 0.98+ AUC.
   - Includes a non-learning heuristic audit demonstrating the mathematical origin of feature leakage.

2. **Sparse Adaptive Attention with Node & Edge Gating (Reviewer Comment 3):**
   - **Adaptive Node Representation Gating (ANR):** $g_v = \text{sigmoid}(\|\hat{h}_v\|_2 - |\tau|)$ continuously scales node embeddings.
   - **Differentiable Edge-Level Gating (DEG):** $e_{uv} = \text{sigmoid}(\text{MLP}([h_u \,\|\, h_v]) - |\tau|)$ provides dynamic graph sparsification and message denoising.

3. **Parallel GCN-SAGA Dual-Branch Architecture (Reviewer Comment 4):**
   - Both branches operate simultaneously on identical hidden states.
   - Evaluated using **Centered Kernel Alignment (CKA)** and directional **Cosine Similarity**, demonstrating complementary, non-redundant feature learning.
   - Outperforms sequential GCN$\to$GAT architectures across multiple random seeds.

4. **Dual-View Contrastive Learning (Reviewer Comment 5):**
   - Cross-view NT-Xent objective aligning heterogeneous graph embeddings (View A) with homogeneous similarity embeddings (View B).
   - Independent disease-side versus microbe-side ablations and temperature $\tau_{\text{CL}}$ hyperparameter scanning.

5. **External Blind Validation on Disbiome & Literature (Reviewer Comment 6):**
   - Candidate pool ranking percentiles (top 99.6%).
   - Multi-seed prediction stability analysis.
   - Bipartite graph topological shortest path distance audit ($\ge 3$ proving non-trivial multi-hop discovery).
   - Confirmed 75% of novel case-study predictions against independent databases (**Disbiome**, **gutMDisorder**) and PubMed PMIDs.

6. **Production-Ready REST Microservice (Reviewer Comment 7):**
   - Built-in REST API server for real-time inference and prediction queries without external web framework bloat.

---

## 📂 Repository Structure

```
sgat_clmda_framework/
│
├── config.py                 # Central hyperparameter configuration
├── data/
│   ├── dataset_loader.py     # HMDAD dataset parser & 5-fold partitioner
│   ├── similarity.py         # Leakage-free fold GIP, Cosine, & Integrated similarities
│   └── graph_builder.py      # Dual-view graph generator (Heterogeneous & Similarity)
│
├── models/
│   ├── layers.py             # SAGA layers (Node Norm Gating & Differentiable Edge Gating)
│   ├── encoders.py           # Parallel, Serial, and Ablation graph encoders
│   └── sgat_model.py         # SGAT_CLMDA architecture and decoders
│
├── training/
│   ├── losses.py             # Weighted BCE and modular NT-Xent contrastive loss
│   ├── trainer.py            # Cosine annealing training engine and early stopping
│   └── evaluator.py          # AUC, AUPR, and ROC/PR metric calculation
│
├── analysis/
│   ├── leakage_audit.py      # Non-learning heuristics & feature leakage ablation
│   ├── cka_similarity.py     # Linear CKA and Cosine branch similarity analysis
│   ├── ablation_suite.py     # Serial vs. Parallel & Contrastive Learning ablations
│   ├── graph_proximity.py    # Bipartite shortest path and shared neighbor audit
│   ├── case_study_engine.py  # Ranking percentiles, stability, & Disbiome validation
│   └── visualization.py      # Automated publication-quality figure generation
│
├── service/
│   ├── api.py                # REST Microservice API server (GET /health, /predict/top, /predict/pair)
│   └── client.py             # Python client SDK for automated inference
│
├── main.py                   # Master CLI runner reproducing all experiments
├── requirements.txt          # Python dependencies
└── README.md                 # Complete documentation
```

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/<your-username>/SGAT-CLMDA.git
cd SGAT-CLMDA
pip install -r sgat_clmda_framework/requirements.txt
```

### 2. Reproduce All Experiments & Audits
Run the master experiment runner:
```bash
python run_experiments.py
```
This executes:
- Leakage-free 5-fold cross-validation.
- Non-learning heuristics and feature leakage ablation.
- CKA & cosine representation similarity analysis.
- Parallel vs. Serial head-to-head comparison across 5 random seeds.
- Contrastive learning component ablations and temperature scan.
- Case study predictions with graph proximity and Disbiome validation.
- Generates all publication plots in `sgat_clmda_outputs/`.

---

## 🌐 Running the REST Microservice

Launch the microservice API server:
```bash
python -m sgat_clmda_framework.main --serve --port 8000
```

### Endpoints:
- `GET /health`: Health status, device info, and model metadata.
- `GET /predict/top?disease=<name>&k=10`: Retrieve top-$k$ novel predictions with pool percentiles and Disbiome validation status.
- `GET /predict/pair?disease=<name>&microbe=<name>`: Retrieve association score and bipartite topological path length.
- `GET /diseases`: List all 39 indexed diseases.
- `GET /microbes`: List all 292 indexed microbes.

### Python Client Example:
```python
from sgat_clmda_framework.service.client import SGATClient

client = SGATClient("http://localhost:8000")
print(client.health())

# Predict top-10 novel microbes for Asthma
asthma_preds = client.predict_top_k("Asthma", k=10)
for p in asthma_preds['top_k']:
    print(f"Rank {p['rank']}: {p['microbe']} (Score: {p['score']:.4f}, Validated: {p['external_validation']})")
```

---

## 📊 Benchmark Results

| Model | Evaluation Protocol | 5-Fold CV AUC | 5-Fold CV AUPR |
| :--- | :--- | :---: | :---: |
| **KATZHMDA** [3] | Standard | 0.8703 | 0.8740 |
| **NTSHMDA** [13] | Standard | 0.8982 | 0.8930 |
| **GCATCMDA** [7] | Honest (Fold Recalculated) | 0.9080 | 0.9130 |
| **SGAT-CLMDA (Ours)** | **Honest (Strict Recomputation)** | **0.9220 ± 0.0196** | **0.9151 ± 0.0244** |

---

## 📜 Citation
If you use this code or findings in your research, please cite:
```bibtex
@article{kaarthikeyan2026sgat,
  title={SGAT-CLMDA: A Hybrid Sparse Graph Attention Network with Contrastive Learning for Microbe-Disease Association Prediction},
  author={Kaarthikeyan, A. R. and Prajesh, K.},
  journal={Discover Artificial Intelligence},
  year={2026}
}
```
