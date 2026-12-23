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

def _gauss_ntshmda(A_bin):
    nd_, nm_ = A_bin.shape
    frob2 = float(np.sum(A_bin ** 2)) + 1e-12
    gamad, gamam = nd_ / frob2, nm_ / frob2
    sqd = (A_bin ** 2).sum(1)
    kd = np.exp(-gamad * np.maximum(sqd[:, None] + sqd[None, :] - 2 * A_bin @ A_bin.T, 0))
    sqm = (A_bin ** 2).sum(0)
    km = np.exp(-gamam * np.maximum(sqm[:, None] + sqm[None, :] - 2 * A_bin.T @ A_bin, 0))
    return kd, km

def _row_norm(M):
    s = M.sum(1, keepdims=True)
    return np.divide(M, s, out=M.copy(), where=s > 0)

def run_classical(method, sp, seed, SD, SM, A_for_sim=None):
    A = sp['A_tr']
    if method == 'katz':
        W = np.zeros((nd + nm, nd + nm)); sd, sm = SD.copy(), SM.copy()
        np.fill_diagonal(sd, 0); np.fill_diagonal(sm, 0)
        W[:nd, :nd] = sd; W[nd:, nd:] = sm; W[:nd, nd:] = A; W[nd:, :nd] = A.T
        S = np.zeros_like(W); P = np.eye(len(W))
        for l in range(1, 5): P = P @ W; S += (0.01 ** (l - 1)) * P
        return _ev(sp, S[:nd, nd:])
    elif method == 'ntshmda_rwr':
        # Exact official port of yahuilong/NTSHMDA (NTSHMDA.m, gaussiansimilarity.m, row_norm.m)
        Af = A.astype(float)
        DS_g, MS_g = _gauss_ntshmda(Af if A_for_sim is None else A_for_sim.astype(float))
        gamma, phi, delte, beta1, beta2, iters = 0.7, 0.9, 0.3, 0.8, 0.2, 10
        Am_i, Ad_i = (Af @ MS_g) * Af, (DS_g @ Af) * Af
        W_dd, W_mm = _row_norm(DS_g), _row_norm(MS_g)
        ds_zero = (Af.sum(1) == 0)[:, None]
        ms_zero = (Af.sum(0) == 0)[:, None]

        def _make_W(B):
            W = np.zeros((nd + nm, nd + nm), dtype=float)
            W[:nd, :nd] = np.where(ds_zero, W_dd, (1.0 - phi) * W_dd)
            W[:nd, nd:] = phi * _row_norm(B.T).T
            W[nd:, :nd] = phi * _row_norm(B).T
            W[nd:, nd:] = np.where(ms_zero, W_mm, (1.0 - phi) * W_mm)
            return W

        W1, W2 = _make_W(Am_i), _make_W(Ad_i)
        M0 = np.eye(nd + nm, dtype=float)
        M0[:nd, :nd] *= (1.0 - delte) / nd
        M0[nd:, nd:] *= delte / nm
        P1, P2 = M0.copy(), M0.copy()
        for _ in range(iters):
            P1 = (1.0 - gamma) * (W1 @ P1) + gamma * M0
            P2 = (1.0 - gamma) * (W2 @ P2) + gamma * M0
        P = (beta1 * P1 + beta2 * P2) / (beta1 + beta2)
        return _ev(sp, P[:nd, nd:])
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
            A_sim = ds.A if prot == 'leaky' else sp['A_tr']
            for m in ['katz', 'ntshmda_rwr', 'grnmf', 'item_cf']:
                auc, aupr = run_classical(m, sp, seed, SD, SM, A_for_sim=A_sim)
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
