"""Fast numpy-only classical baseline runner across seeds 101-110 (50 runs, both protocols)."""
import os, json, time, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE

ds = DatasetLoader(Config().data_path, 42)
nd, nm = ds.nd, ds.nm
OUT = "sgat_clmda_outputs/baselines_v2_raw.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}

def _ev(sp, S):
    y = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
    s = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

def _sdiv(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

def run_classical(method, sp, seed, SD, SM):
    A = sp['A_tr']
    if method == 'katz':
        W = np.zeros((nd + nm, nd + nm)); sd, sm = SD.copy(), SM.copy()
        np.fill_diagonal(sd, 0); np.fill_diagonal(sm, 0)
        W[:nd, :nd] = sd; W[nd:, nd:] = sm; W[:nd, nd:] = A; W[nd:, :nd] = A.T
        S = np.zeros_like(W); P = np.eye(len(W))
        for l in range(1, 5): P = P @ W; S += (0.01 ** (l - 1)) * P
        return _ev(sp, S[:nd, nd:])
    elif method == 'ntshmda_rwr':
        Af = A.astype(float); eta, phi, delta, iters = 0.7, 0.9, 0.3, 10
        nm_, nd_ = Af @ SM, SD @ Af; a, b = Af * nm_, Af * nd_
        Wdm = phi * _sdiv(a, a.sum(1, keepdims=True)); Wmd = phi * _sdiv(b, b.sum(0, keepdims=True))
        cd = np.where(Af.sum(1) > 0, 1 - phi, 1.0)[:, None]; cm = np.where(Af.sum(0) > 0, 1 - phi, 1.0)[:, None]
        T = np.zeros((nd + nm, nd + nm))
        T[:nd, :nd] = (cd * _sdiv(SD, SD.sum(1, keepdims=True))).T
        T[nd:, nd:] = (cm * _sdiv(SM, SM.sum(1, keepdims=True))).T
        T[nd:, :nd], T[:nd, nd:] = Wdm.T, Wmd
        P0 = np.diag(np.r_[np.full(nd, 1 - delta), np.full(nm, delta)]); P = P0.copy()
        for _ in range(iters): P = (1 - eta) * T @ P + eta * P0
        return _ev(sp, P[nd:, :nd].T + P[:nd, nd:])
    elif method == 'grnmf':
        rng = np.random.RandomState(seed + sp['fold']); k, lam = 10, 0.1
        U = rng.rand(nd, k) + 0.1; V = rng.rand(nm, k) + 0.1
        sd, sm = SD.copy(), SM.copy(); np.fill_diagonal(sd, 0); np.fill_diagonal(sm, 0)
        Dd, Dm = np.diag(sd.sum(1)), np.diag(sm.sum(1)); e = 1e-9
        for _ in range(200):
            U *= (A @ V + lam * sd @ U) / (U @ (V.T @ V) + lam * Dd @ U + e)
            V *= (A.T @ U + lam * sm @ V) / (V @ (U.T @ U) + lam * Dm @ V + e)
        return _ev(sp, U @ V.T)
    elif method == 'item_cf':
        sm = SM.copy(); np.fill_diagonal(sm, 0)
        return _ev(sp, A @ sm)

SD_full, SM_full = SE.compute_full_similarities(ds.A)
t0 = time.perf_counter()
for seed in range(101, 111):
    for sp in ds.get_kfold_splits(5, shuffle_seed=seed):
        SD_h, SM_h = SE.compute_fold_similarities(sp['A_tr'])
        for prot, (SD, SM) in [('honest', (SD_h, SM_h)), ('leaky', (SD_full, SM_full))]:
            for m in ['katz', 'ntshmda_rwr', 'grnmf', 'item_cf']:
                auc, aupr = run_classical(m, sp, seed, SD, SM)
                k = f"{m}|{prot}|{seed}|{sp['fold']}"
                res[k] = {"method": m, "protocol": prot, "seed": seed, "fold": sp['fold'], "auc": auc, "aupr": aupr}

with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
print(f"Done 400 classical runs in {time.perf_counter()-t0:.2f}s!")
for m in ['katz', 'ntshmda_rwr', 'grnmf', 'item_cf']:
    for prot in ['honest', 'leaky']:
        vals = [res[f"{m}|{prot}|{s}|{f}"]['auc'] for s in range(101, 111) for f in range(5)]
        ap = [res[f"{m}|{prot}|{s}|{f}"]['aupr'] for s in range(101, 111) for f in range(5)]
        print(f"  {m:12s} ({prot:6s}): AUC = {np.mean(vals):.4f} +/- {np.std(vals):.4f} | AUPR = {np.mean(ap):.4f} +/- {np.std(ap):.4f}")
