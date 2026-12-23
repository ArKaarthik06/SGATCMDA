"""Diagnostics of the final model on seed 101 (five folds): learned-threshold trajectories (Fig. 5) and held-out score separation (Fig. 8)."""
import json, numpy as np, torch
from sklearn.metrics import roc_auc_score
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from final_model import FinalSGAT, train_final, predict
torch.set_num_threads(2); cfg = Config(); ds = DatasetLoader(cfg.data_path, 42); seed = 101
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
out = {'tau_traj': {}, 'final_tau': {}, 'test_pos': [], 'test_neg': [], 'auc': {}}
for sp in ds.get_kfold_splits(5, shuffle_seed=seed):
    A = sp['A_tr']; SDh, SMh = SE.compute_fold_similarities(A); rng = np.random.RandomState(seed * 10 + sp['fold']); n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]]); tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]]); ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32)
    torch.manual_seed(seed * 100 + sp['fold']); model = FinalSGAT(ds.nd, ds.nm, ds.nd + ds.nm).to(dev)
    taus = train_final(model, A, td, tm, ty, rng, record_tau=True); S = predict(model, A, SDh, SMh)
    pos, neg = S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]
    out['tau_traj'][sp['fold']] = taus; out['final_tau'][sp['fold']] = taus[-1]; out['test_pos'] += pos.tolist(); out['test_neg'] += neg.tolist()
    out['auc'][sp['fold']] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
    print('fold', sp['fold'], 'AUC', round(out['auc'][sp['fold']], 4), 'final tau', round(taus[-1], 4), flush=True)
    json.dump(out, open('sgat_clmda_outputs/final_diagnostics.json', 'w'))
