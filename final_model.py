"""Final SGAT-CLMDA: model class and training routine shared by the case-study and diagnostic scripts (identical to run_final_variants.py, variant `final`)."""
import numpy as np, torch, torch.nn as nn
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss

T = lambda a: torch.tensor(a, dtype=torch.float32)

class FinalSGAT(SGAT_CLMDA):
    """3-layer parallel GCN + PreNorm-NGA encoder (View A), similarity-weighted GCN (View B), full-geometry bilinear decoder."""
    def __init__(self, nd, nm, feat_dim, n_layers=3, out_dim=64, dropout=0.3, init_tau=0.3, **kw):
        super().__init__(nd, nm, feat_dim, n_layers=n_layers, out_dim=out_dim,
                         dropout=dropout, decoder_type="bilinear", init_tau=init_tau, **kw)

def train_final(model, A, td, tm, ty, rng, epochs=120, lr=0.002, lam_cl=0.05, tau_cl=0.1, mask=0.5, record_tau=False):
    """Masked-edge training: at every epoch a random 50 % of the training associations is hidden from the graph, the node features and the similarities."""
    dev = next(model.parameters()).device
    nd, nm = model.nd, model.nm
    td, tm, ty = td.to(dev), tm.to(dev), ty.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    pd_, pm_ = np.where(A == 1); taus = []
    for epoch in range(epochs):
        model.train(); keep = rng.rand(len(pd_)) >= mask
        A_msg = np.zeros_like(A); A_msg[pd_[keep], pm_[keep]] = 1.0
        SD, SM = SE.compute_fold_similarities(A_msg)
        X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3); ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
        ew_h, ew_d, ew_m = GraphBuilder.build_edge_weights(nd, ei, ei_d, ei_m, SD, SM, device=dev)
        opt.zero_grad()
        scores, zd, zm, zd_A, zm_A, zd_B, zm_B = model(
            X.to(dev), ei.to(dev), T(SD).to(dev), T(SM).to(dev), ei_d.to(dev), ei_m.to(dev),
            ew_h=ew_h, ew_d=ew_d, ew_m=ew_m
        )
        l_tot, _, _ = total_loss(scores[td, tm], ty, zd_A, zd_B, zm_A, zm_B, lam_cl=lam_cl, tau_cl=tau_cl, cl_mode='both')
        l_tot.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if record_tau: taus.append(float(np.mean(list(model.get_tau_history().values()))))
    return taus

def predict(model, A, SD, SM):
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        X, ei = GraphBuilder.build_hetero_network(A, SD, SM, 0.3); ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
        ew_h, ew_d, ew_m = GraphBuilder.build_edge_weights(model.nd, ei, ei_d, ei_m, SD, SM, device=dev)
        return model(
            X.to(dev), ei.to(dev), T(SD).to(dev), T(SM).to(dev), ei_d.to(dev), ei_m.to(dev),
            ew_h=ew_h, ew_d=ew_d, ew_m=ew_m
        )[0].detach().cpu().numpy()
