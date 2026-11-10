"""Final SGAT-CLMDA: model class and training routine shared by the case-study and diagnostic scripts (identical to run_final_variants.py, variant `final`)."""
import numpy as np, torch, torch.nn as nn
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss

T = lambda a: torch.tensor(a, dtype=torch.float32)

class FinalSGAT(SGAT_CLMDA):
    """3-layer parallel GCN + NGA encoder (View A), similarity-graph encoders (View B), layer-normalised scaled bilinear decoder."""
    def __init__(self, nd, nm, feat_dim, n_layers=3, out_dim=64, dropout=0.3, **kw):
        super().__init__(nd, nm, feat_dim, n_layers=n_layers, out_dim=out_dim, dropout=dropout, **kw)
        self.ln_d = nn.LayerNorm(out_dim); self.ln_m = nn.LayerNorm(out_dim)
        self.W = nn.Parameter(torch.eye(out_dim) * 0.5); self.scale = np.sqrt(out_dim); self.bias = nn.Parameter(torch.zeros(1))
    def decode(self, zd, zm):
        return torch.sigmoid((self.ln_d(zd) @ self.W @ self.ln_m(zm).T) / self.scale + self.bias)

def train_final(model, A, td, tm, ty, rng, epochs=120, lr=0.002, lam_cl=0.05, mask=0.5, record_tau=False):
    """Masked-edge training: at every epoch a random 50 % of the training associations is hidden from the graph, the node features and the similarities."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    pd_, pm_ = np.where(A == 1); taus = []
    for epoch in range(epochs):
        model.train(); keep = rng.rand(len(pd_)) >= mask
        A_msg = np.zeros_like(A); A_msg[pd_[keep], pm_[keep]] = 1.0
        SD, SM = SE.compute_fold_similarities(A_msg)
        X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3); ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
        opt.zero_grad(); scores, zd, zm, zd_A, zm_A, zd_B, zm_B = model(X, ei, T(SD), T(SM), ei_d, ei_m)
        l_tot, _, _ = total_loss(scores[td, tm], ty, zd_A, zd_B, zm_A, zm_B, lam_cl=lam_cl, cl_mode='both')
        l_tot.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if record_tau: taus.append(float(np.mean(list(model.get_tau_history().values()))))
    return taus

def predict(model, A, SD, SM):
    model.eval()
    with torch.no_grad():
        X, ei = GraphBuilder.build_hetero_network(A, SD, SM, 0.3); ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
        return model(X, ei, T(SD), T(SM), ei_d, ei_m)[0].detach().cpu().numpy()
