"""Final SGAT-CLMDA (3-layer parallel GCN + NGA encoder, View B, NT-Xent lambda 0.05, layer-normalised scaled bilinear decoder, masked-edge training 0.5,
lr 0.002 cosine, 120 epochs, 2:1 training negatives) and its matched variants. usage: python run_final_variants.py <variant> <seeds comma-separated>
variants: final | leaky | gcn_only | gat_only | serial | no_cl | two_layer | dot | leaky_gcn_only | leaky_gat_only | leaky_serial
Model and training code are the code of test_pure_neural_stable.py (the `final` variant is identical); the other variants change exactly one factor.
leaky = similarities, node features and similarity graphs computed once from the FULL association matrix (original protocol); everything else identical.
Evaluation: balanced test sets of the held-out associations plus an equal number of sampled unrecorded pairs (DatasetLoader splits)."""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss

variant = sys.argv[1]; SEEDS = [int(x) for x in sys.argv[2].split(',')]
torch.set_num_threads(int(os.environ.get('NT', 2)))
cfg = Config(); ds = DatasetLoader(cfg.data_path, 42); nd, nm = ds.nd, ds.nm
OUT = f'sgat_clmda_outputs/final_{variant}_{os.environ.get("TAG", "x")}.json'; res = json.load(open(OUT)) if os.path.exists(OUT) else {}
SD_FULL, SM_FULL = SE.compute_full_similarities(ds.A)
LEAKY = variant.startswith('leaky'); base = variant[len('leaky_'):] if variant.startswith('leaky_') else variant     # leaky_<encoder> = original protocol with that encoder
MODEL_KW = {'gcn_only': dict(encoder_type='gcn_only'), 'gat_only': dict(encoder_type='gat_only'), 'serial': dict(architecture='serial')}.get(base, {})
N_LAYERS = 2 if base == 'two_layer' else 3; LAM = 0.0 if base == 'no_cl' else 0.05; DECODER = 'dot' if base == 'dot' else 'bilinear'

def ev(sp, S):
    y = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
    s = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

class FinalSGAT(SGAT_CLMDA):
    def __init__(self, nd, nm, feat_dim, n_layers=3, out_dim=64, dropout=0.3, **kw):
        super().__init__(nd, nm, feat_dim, n_layers=n_layers, out_dim=out_dim, dropout=dropout, **kw)
        self.ln_d = nn.LayerNorm(out_dim); self.ln_m = nn.LayerNorm(out_dim)
        self.W = nn.Parameter(torch.eye(out_dim) * 0.5); self.scale = np.sqrt(out_dim); self.bias = nn.Parameter(torch.zeros(1))
    def decode(self, zd, zm):
        if DECODER == 'dot': return torch.sigmoid(zd @ zm.T)
        return torch.sigmoid((self.ln_d(zd) @ self.W @ self.ln_m(zm).T) / self.scale + self.bias)

T = lambda a: torch.tensor(a, dtype=torch.float32)
for seed in SEEDS:
    for sp in ds.get_kfold_splits(5, shuffle_seed=seed):
        key = f"{seed}|{sp['fold']}"
        if key in res: continue
        A = sp['A_tr']; SDh, SMh = (SD_FULL, SM_FULL) if LEAKY else SE.compute_fold_similarities(A)
        rng = np.random.RandomState(seed * 10 + sp['fold']); n_neg = len(sp['tr_pd']) * 2; ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
        td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]]); tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]])
        ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32)
        pd_, pm_ = np.where(A == 1); torch.manual_seed(seed + sp['fold'])
        model = FinalSGAT(nd, nm, nd + nm, n_layers=N_LAYERS, dropout=0.3, **MODEL_KW)
        opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-5)
        for epoch in range(120):
            model.train(); keep = rng.rand(len(pd_)) >= 0.5
            A_msg = np.zeros_like(A); A_msg[pd_[keep], pm_[keep]] = 1.0
            SD, SM = (SD_FULL, SM_FULL) if LEAKY else SE.compute_fold_similarities(A_msg)
            X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3); ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
            opt.zero_grad(); scores, zd, zm, zd_A, zm_A, zd_B, zm_B = model(X, ei, T(SD), T(SM), ei_d, ei_m)
            l_tot, _, _ = total_loss(scores[td, tm], ty, zd_A, zd_B, zm_A, zm_B, lam_cl=LAM, cl_mode='both')
            l_tot.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        model.eval()
        with torch.no_grad():
            X_f, ei_f = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3); ei_d_f, ei_m_f = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
            s = model(X_f, ei_f, T(SDh), T(SMh), ei_d_f, ei_m_f)[0].detach().cpu().numpy()
        res[key] = list(ev(sp, s)); json.dump(res, open(OUT, 'w')); print(variant, key, [round(x, 4) for x in res[key]], flush=True)
