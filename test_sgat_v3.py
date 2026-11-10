  
   import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss

cfg = Config()
ds = DatasetLoader(cfg.data_path, 42)
nd, nm = ds.nd, ds.nm

def ev(sp, S):
    y = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
    s = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

# SGAT-CLMDA with:
# - Parallel GCN + NGA Dual-Branch Encoder (View A)
# - View B Encoders (SD, SM)
# - Residual View Fusion (zd_A + zd_B instead of ReLU squeeze)
# - Bilinear Link Prediction Head (zd @ W @ zm.T + b)
# - Dual-view Contrastive Loss
class SGAT_CLMDA_V3(SGAT_CLMDA):
    def __init__(self, nd, nm, feat_dim, n_layers=3, out_dim=64, **kw):
        super().__init__(nd, nm, feat_dim, n_layers=n_layers, out_dim=out_dim, **kw)
        self.W = nn.Parameter(torch.eye(out_dim))
        self.bias = nn.Parameter(torch.zeros(1))
        # Residual fusion layer
        self.fuse_d = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim))
        self.fuse_m = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim))

    def encode(self, X, ei_h, FD, FM, ei_d, ei_m):
        z_A = self.enc_A(X, ei_h)
        zd_A = z_A[:self.nd]
        zm_A = z_A[self.nd:]
        zd_B = self.enc_B_d(FD, ei_d)
        zm_B = self.enc_B_m(FM, ei_m)
        
        # Residual combination preserves both topological and manifold signals
        zd = zd_A + self.fuse_d(zd_B)
        zm = zm_A + self.fuse_m(zm_B)
        return zd, zm, zd_A, zm_A, zd_B, zm_B

    def decode(self, zd, zm):
        return torch.sigmoid(zd @ self.W @ zm.T + self.bias)

def run_test(seed=42):
    aucs = []
    for sp in ds.get_kfold_splits(5, shuffle_seed=seed):
        A = sp['A_tr']
        SDh, SMh = SE.compute_fold_similarities(A)
        rng = np.random.RandomState(seed * 10 + sp['fold'])
        
        ns = rng.choice(len(ds.neg_d_all), len(sp['tr_pd']) * 2, replace=False)
        td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]])
        tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]])
        ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(len(ns))], dtype=torch.float32)

        pd_, pm_ = np.where(A == 1)
        torch.manual_seed(seed + sp['fold'])
        model = SGAT_CLMDA_V3(nd, nm, nd + nm, n_layers=3, dropout=0.3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)

        for epoch in range(120):
            model.train()
            keep = rng.rand(len(pd_)) >= 0.5
            A_msg = np.zeros_like(A); A_msg[pd_[keep], pm_[keep]] = 1.0
            SD, SM = SE.compute_fold_similarities(A_msg)
            X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3)
            ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
            
            optimizer.zero_grad()
            scores, zd, zm, zd_A, zm_A, zd_B, zm_B = model(
                X, ei, torch.tensor(SD, dtype=torch.float32), torch.tensor(SM, dtype=torch.float32), ei_d, ei_m
            )
            l_tot, _, _ = total_loss(scores[td, tm], ty, zd_A, zd_B, zm_A, zm_B, lam_cl=0.05, cl_mode='both')
            l_tot.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            X_f, ei_f = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3)
            ei_d_f, ei_m_f = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
            scores, _, _, _, _, _, _ = model(
                X_f, ei_f, torch.tensor(SDh, dtype=torch.float32), torch.tensor(SMh, dtype=torch.float32), ei_d_f, ei_m_f
            )
            auc, aupr = ev(sp, scores.detach().cpu().numpy())
            aucs.append(auc)
            print(f"Seed {seed} Fold {sp['fold']}: AUC = {auc:.4f}")
    print(f"Seed {seed} Mean AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")

run_test(42)
run_test(11)

