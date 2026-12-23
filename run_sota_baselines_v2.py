r"""
Comprehensive SOTA & Classical Baseline Suite (Reviewer 4 Concern 1).
Automatically runs all neural baselines on NVIDIA CUDA GPU (RTX 5050) when available.
Evaluates ALL baselines on the EXACT SAME 50 paired splits & test negatives (seeds 101-110, 5 folds)
under BOTH protocols ('honest' per-fold similarity recomputation vs 'leaky' full-matrix similarity).
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv, GATConv
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import roc_auc_score, average_precision_score
from concurrent.futures import ProcessPoolExecutor, as_completed

def _ev(sp, S):
    y = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
    s = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

def _sym_norm_dense(A):
    At = A + np.eye(A.shape[0], dtype=np.float32)
    d = At.sum(1)
    d_inv = np.where(d > 0, np.power(np.maximum(d, 1e-12), -0.5), 0.0)
    return (d_inv[:, None] * At * d_inv[None, :]).astype(np.float32)

def _rwr_exact(S, restart=0.3):
    n = S.shape[0]
    A = 0.5 * (S + S.T)
    np.fill_diagonal(A, 0.0)
    col_sum = A.sum(0, keepdims=True)
    A = A + np.diag((col_sum.ravel() == 0).astype(float))
    P = A / A.sum(0, keepdims=True)
    return (np.linalg.inv(np.eye(n) - (1.0 - restart) * P) @ (restart * np.eye(n))).astype(np.float32)

# ==============================================================================
# 1. GCATCMDA faithful paper replica (Jiang et al., Front. Microbiol. 2024; GCNAT backbone)
# ==============================================================================
def _gcat_kernel(P):
    sq = (P ** 2).sum(1)
    lam = 1.0 / (sq.mean() + 1e-8)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0)
    return np.exp(-lam * d2).astype(np.float32)

def _gcat_edges(K, thr=0.4):
    r, c = np.where((K >= thr) & (np.eye(len(K)) == 0))
    if len(r) == 0:
        r = c = np.arange(len(K))
    return torch.tensor(np.stack([r, c]), dtype=torch.long)

class _GCATBlock(nn.Module):
    def __init__(self, in_dim, fd=128, heads=2, layers=3):
        super().__init__()
        self.proj = nn.Linear(in_dim, fd, bias=False)
        self.gcn = nn.ModuleList([GCNConv(fd, fd) for _ in range(layers)])
        self.gat = nn.ModuleList([GATConv(fd, fd, heads=heads, concat=False) for _ in range(layers)])
        self.Wa = nn.Linear(layers * fd, fd, bias=False)
        self.Wb = nn.Linear(fd, fd, bias=False)
    def forward(self, x, ei):
        # Follows Sun et al. (2022) GCNAT cited in Jiang et al. (2024): 3 GCN layers each attended by GAT -> Dual Fusion
        cur, Z = self.proj(x), []
        for g, a in zip(self.gcn, self.gat):
            cur = F.relu(g(cur, ei))
            Z.append(F.elu(a(cur, ei)))
        prod = Z[0]
        for z in Z[1:]:
            prod = prod * z
        return self.Wa(torch.cat(Z, -1)) + self.Wb(prod)

class GCATCMDA_Replica(nn.Module):
    def __init__(self, nd, nm):
        super().__init__()
        self.nd = nd
        self.enc_A = _GCATBlock(nd + nm)
        self.enc_Sd = _GCATBlock(nd)
        self.enc_Sm = _GCATBlock(nm)
    def forward(self, H0, G_ei, KD, ed, KM, em):
        zA = self.enc_A(H0, G_ei)
        zdA, zmA = zA[:self.nd], zA[self.nd:]
        zdS, zmS = self.enc_Sd(KD, ed), self.enc_Sm(KM, em)
        zd, zm = torch.cat([zdA, zdS], -1), torch.cat([zmA, zmS], -1)
        return zd @ zm.T, zdA, zdS, zmA, zmS

def _grace_loss(u, v, tau=1.0):
    u, v = F.normalize(u, dim=-1), F.normalize(v, dim=-1)
    n = u.shape[0]
    def one(a, b):
        inter = torch.exp(a @ b.T / tau)
        intra = torch.exp(a @ a.T / tau)
        eye = torch.eye(n, device=a.device, dtype=torch.bool)
        pos = inter.diag()
        neg = inter.masked_fill(eye, 0).sum(1) + intra.masked_fill(eye, 0).sum(1)
        return -torch.log(pos / (pos + neg + 1e-8))
    return 0.5 * (one(u, v) + one(v, u)).mean()

def run_gcatcmda(sp, ds, seed, protocol, lr, dev):
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr']
    P_d, P_m = (ds.A, ds.A.T) if protocol == 'leaky' else (A, A.T)
    KD, KM = _gcat_kernel(P_d), _gcat_kernel(P_m)
    n = nd + nm
    H0 = np.zeros((n, n), np.float32)
    H0[:nd, :nd] = KD; H0[nd:, nd:] = KM
    dr, mc = np.where(A == 1)
    G_ei = torch.tensor(np.stack([np.r_[dr, nd + mc], np.r_[nd + mc, dr]]), dtype=torch.long, device=dev)
    rng = np.random.RandomState(seed * 10 + sp['fold'])
    ns = rng.choice(len(ds.neg_d_all), len(sp['tr_pd']), replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(len(ns))], dtype=torch.float32, device=dev)
    T = lambda a: torch.tensor(a, device=dev)
    H0t, KDt, KMt = T(H0), T(KD), T(KM)
    ed, em = _gcat_edges(KD, 0.4).to(dev), _gcat_edges(KM, 0.4).to(dev)
    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    model = GCATCMDA_Replica(nd, nm).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    model.train()
    for _ in range(100):
        opt.zero_grad()
        logits, zdA, zdS, zmA, zmS = model(H0t, G_ei, KDt, ed, KMt, em)
        loss = F.binary_cross_entropy_with_logits(logits[td, tm], ty) + 0.2 * (_grace_loss(zdA, zdS, 1.0) + _grace_loss(zmA, zmS, 1.0))
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = torch.sigmoid(model(H0t, G_ei, KDt, ed, KMt, em)[0]).detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 2. GATMDA Official GitHub Repo Port (Long et al., Brief. Bioinform. 2021; greenary-John/GATMDA)
# ==============================================================================
class _Official_GATMDA_Head(nn.Module):
    def __init__(self, in_dim, out_sz=8):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(in_dim, out_sz))
        self.w2 = nn.Parameter(torch.empty(2 * in_dim, out_sz))
        self.f1 = nn.Linear(in_dim, 1)
        self.f2 = nn.Linear(in_dim, 1)
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def forward(self, seq, bias_mat, in_drop=0.1, coef_drop=0.1, training=True):
        if training and in_drop > 0:
            seq = F.dropout(seq, p=in_drop, training=True)
        e = self.f1(seq) + self.f2(seq).T
        coefs = F.softmax(F.leaky_relu(e, negative_slope=0.2) + bias_mat, dim=1)
        if training and coef_drop > 0:
            coefs = F.dropout(coefs, p=coef_drop, training=True)
        seq_fts = F.dropout(seq, p=in_drop, training=True) if (training and in_drop > 0) else seq
        neigh = coefs @ seq_fts
        ag1 = (seq_fts + neigh) @ self.w1
        ag2 = torch.cat([seq_fts, neigh], dim=-1) @ self.w2
        return F.elu(ag1) + F.elu(ag2)

class GATMDA_Official(nn.Module):
    def __init__(self, in_dim, nd):
        super().__init__()
        self.nd = nd
        # Exact greenary-John/GATMDA gat.py line 18: sequential head pass into 4x8 concatenation
        self.heads = nn.ModuleList([_Official_GATMDA_Head(in_dim if i == 0 else 8, 8) for i in range(4)])
        self.weight3 = nn.Parameter(torch.empty(32, 32))
        nn.init.xavier_uniform_(self.weight3)

    def forward(self, feat, bias_mat, training=True):
        inp = feat
        outs = []
        for h in self.heads:
            out = h(inp, bias_mat, training=training)
            outs.append(out)
            inp = out
        emb = torch.cat(outs, dim=-1)
        U, V = emb[:self.nd], emb[self.nd:]
        return F.relu(U @ self.weight3 @ V.T)

def run_gatmda(sp, ds, seed, protocol, dev):
    nd, nm = ds.nd, ds.nm
    A_tr = sp['A_tr']
    A_adj = ds.A if protocol == 'leaky' else A_tr
    def _gip(P):
        sq = (P ** 2).sum(1)
        lam = 1.0 / (sq.mean() + 1e-12)
        return np.exp(-lam * np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0)).astype(np.float32)

    F1, F2 = _gip(A_adj), _gip(A_adj.T)
    n = nd + nm
    feat = np.zeros((n, n), dtype=np.float32)
    feat[:nd, :nd] = F1; feat[nd:, nd:] = F2
    deg = feat.sum(1); deg[deg == 0] = np.inf
    feat = feat / deg[:, None]

    inter = np.zeros((n, n), dtype=np.float32)
    inter[:nd, nd:] = A_adj; inter[nd:, :nd] = A_adj.T
    mt = np.minimum(inter + np.eye(n, dtype=np.float32), 1.0)
    bias_mat = -1e9 * (1.0 - mt)

    labels_tr = np.where(A_tr == 1, 1.0, 0.001).astype(np.float32)
    mask_pos = A_tr.astype(np.float32)
    npos = int(A_tr.sum())
    unk_idx = np.where(ds.A.reshape(-1) == 0)[0]

    torch.manual_seed(seed + sp['fold']); random.seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    rng = np.random.RandomState(seed * 10 + sp['fold'])
    ft, bt = torch.tensor(feat, device=dev), torch.tensor(bias_mat, device=dev)
    lt, mpt = torch.tensor(labels_tr, device=dev), torch.tensor(mask_pos, device=dev)

    model = GATMDA_Official(n, nd).to(dev)
    opt = optim.Adam(model.parameters(), lr=0.005)
    for _ in range(200):
        model.train()
        neg_m = np.zeros(nd * nm, dtype=np.float32)
        neg_m[rng.choice(unk_idx, npos, replace=False)] = 1.0
        nmt = torch.tensor(neg_m.reshape(nd, nm), device=dev)
        opt.zero_grad()
        preds = model(ft, bt, training=True)
        loss_rmse = torch.sqrt(torch.mean(((preds - lt) ** 2) * (mpt + nmt)) + 1e-12)
        loss_l2 = 5e-4 * 0.5 * torch.sum(model.weight3 ** 2)
        (loss_rmse + loss_l2).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model(ft, bt, training=False).detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 3. MADGAN Faithful Paper Replica (Hu et al., Front. Microbiol. 2023; PMC10076708)
# ==============================================================================
class MADGAN_Generator(nn.Module):
    def __init__(self, in_dim, hid=64, L=4):
        super().__init__()
        self.proj = nn.Linear(in_dim, hid)
        self.layers = nn.ModuleList([nn.Linear(hid, hid) for _ in range(L)])
        self.L = L

    def forward(self, Yn, nd):
        h0 = F.relu(self.proj(Yn))
        hs, h = [], h0
        for lin in self.layers:
            f = F.relu(lin(Yn @ h))
            hs.append(f)
            h = h0 + sum(hs) / self.L
        return torch.sigmoid(h[:nd] @ h[nd:].T)

class MADGAN_Discriminator(nn.Module):
    # Linear output layer WGAN critic per Hu et al. (2023) Eq. (23)
    def __init__(self, nm):
        super().__init__()
        self.fc1 = nn.Linear(nm, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, rows):
        return self.fc2(F.leaky_relu(self.fc1(rows), 0.2)).squeeze(-1)

def run_madgan(sp, ds, seed, protocol, dev):
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr'].astype(np.float32)
    SD, SM = SE.compute_full_similarities(ds.A) if protocol == 'leaky' else SE.compute_fold_similarities(A)
    Y = np.zeros((nd + nm, nd + nm), dtype=np.float32)
    Y[:nd, :nd] = SD; Y[nd:, nd:] = SM; Y[:nd, nd:] = A; Y[nd:, :nd] = A.T
    d = np.maximum(Y.sum(1), 1e-12) ** -0.5
    Yn = torch.tensor((d[:, None] * Y * d[None, :]).astype(np.float32), device=dev)
    At = torch.tensor(A, device=dev)

    rng = np.random.RandomState(seed * 10 + sp['fold'])
    n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    G = MADGAN_Generator(nd + nm, hid=64, L=4).to(dev)
    D = MADGAN_Discriminator(nm).to(dev)
    opt_G = optim.RMSprop(G.parameters(), lr=1e-3)
    opt_D = optim.RMSprop(D.parameters(), lr=5e-4)

    for _ in range(200):
        G.train(); D.train()
        with torch.no_grad():
            fake_mat = G(Yn, nd)
        opt_D.zero_grad()
        loss_D = D(fake_mat).mean() - D(At).mean()
        loss_D.backward(); opt_D.step()
        for p in D.parameters():
            p.data.clamp_(-0.01, 0.01)

        opt_G.zero_grad()
        A_hat = G(Yn, nd)
        loss_G = F.binary_cross_entropy(A_hat[td, tm], ty) - 0.05 * D(A_hat).mean()
        loss_G.backward(); opt_G.step()

    G.eval()
    with torch.no_grad():
        S = G(Yn, nd).detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 4. DBGCNMDA Faithful Paper Replica (Chen et al., J. Cell. Mol. Med. 2024; PMC11291560 / HPOFiller)
# ==============================================================================
class DBGCNMDA_Replica(nn.Module):
    def __init__(self, nd_in, nm_in, hid=128):
        super().__init__()
        self.bn_dx, self.bn_mx = nn.BatchNorm1d(nd_in), nn.BatchNorm1d(nm_in)
        self.lin_d, self.lin_m = nn.Linear(nd_in, hid), nn.Linear(nm_in, hid)
        self.bn_d0, self.bn_m0 = nn.BatchNorm1d(hid), nn.BatchNorm1d(hid)
        self.gcn_global = nn.Linear(hid, hid)
        self.bn_g = nn.BatchNorm1d(hid)
        self.l_d1, self.l_d2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.l_m1, self.l_m2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.bn_d1, self.bn_d2 = nn.BatchNorm1d(hid), nn.BatchNorm1d(hid)
        self.bn_m1, self.bn_m2 = nn.BatchNorm1d(hid), nn.BatchNorm1d(hid)
        self.fc_d = nn.Sequential(nn.Linear(hid, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU())
        self.fc_m = nn.Sequential(nn.Linear(hid, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
                                  nn.Linear(32, 32), nn.ReLU())

    def forward(self, xd, xm, A_rel_norm, Sd_norm, Sm_norm, nd):
        xd = self.bn_d0(F.leaky_relu(self.lin_d(self.bn_dx(xd))))
        xm = self.bn_m0(F.leaky_relu(self.lin_m(self.bn_mx(xm))))
        xy = self.bn_g(F.leaky_relu(self.gcn_global(A_rel_norm @ torch.cat([xd, xm], dim=0))))
        xd, xm = xy[:nd], xy[nd:]
        xd = self.bn_d1(F.leaky_relu(self.l_d1(Sd_norm @ xd)))
        xm = self.bn_m1(F.leaky_relu(self.l_m1(Sm_norm @ xm)))
        xd = self.bn_d2(F.leaky_relu(self.l_d2(Sd_norm @ xd)))
        xm = self.bn_m2(F.leaky_relu(self.l_m2(Sm_norm @ xm)))
        return self.fc_d(xd) @ self.fc_m(xm).T

def run_dbgcnmda(sp, ds, seed, protocol, dev):
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr'].astype(np.float32)
    SD, SM = SE.compute_full_similarities(ds.A) if protocol == 'leaky' else SE.compute_fold_similarities(A)
    xd_rwr = _rwr_exact(SD, restart=0.3)
    xm_rwr = _rwr_exact(SM, restart=0.3)
    xd_poly = PolynomialFeatures(degree=3, include_bias=True).fit_transform(xd_rwr)[:, :1000].astype(np.float32)

    Ar = np.zeros((nd + nm, nd + nm), dtype=np.float32)
    Ar[:nd, nd:] = A; Ar[nd:, :nd] = A.T
    Arn = torch.tensor(_sym_norm_dense(Ar), device=dev)
    Sdn = torch.tensor(_sym_norm_dense(SD), device=dev)
    Smn = torch.tensor(_sym_norm_dense(SM), device=dev)
    xdt = torch.tensor(xd_poly, device=dev)
    xmt = torch.tensor(xm_rwr, device=dev)
    tgt = torch.tensor((A * 5.0).astype(np.float32), device=dev)

    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    model = DBGCNMDA_Replica(xd_poly.shape[1], xm_rwr.shape[1], hid=128).to(dev)
    opt = optim.RMSprop(model.parameters(), lr=1e-4, weight_decay=0.01)
    model.train()
    for _ in range(200):
        opt.zero_grad()
        loss = F.mse_loss(model(xdt, xmt, Arn, Sdn, Smn, nd), tgt, reduction='sum')
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model(xdt, xmt, Arn, Sdn, Smn, nd).detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 5. RKGATMDA Official Code Port (Liu et al., BMC Med Inform Decis Mak 2025)
# ==============================================================================
class _RK_AggrLayer(nn.Module):
    def __init__(self, in_feature, out_feature, dropout, nd, nm):
        super().__init__()
        self.dropout, self.nd, self.nm = dropout, nd, nm
        self.W = nn.Parameter(torch.empty(size=(in_feature, out_feature)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_feature, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.a_adj_nd = nn.Parameter(torch.empty(size=(nd, 1)))
        nn.init.normal_(self.a_adj_nd.data, mean=11, std=2.828)
        self.a_adj_nm = nn.Parameter(torch.empty(size=(nm, 1)))
        nn.init.normal_(self.a_adj_nm.data, mean=11, std=2.828)
        self.linear1 = nn.Linear(out_feature, out_feature)
        self.linear2 = nn.Linear(2 * out_feature, out_feature)
        self.bn = nn.BatchNorm1d(out_feature)
        self.out_feature = out_feature

    def forward(self, adj, h):
        Wh = torch.matmul(h, self.W)
        e = F.leaky_relu((Wh @ self.a[:self.out_feature]) * (Wh @ self.a[self.out_feature:]).T)
        adj_ = F.dropout(self._adj_to_attention(adj, e), self.dropout, training=self.training)
        h_prime = self.bn(torch.matmul(adj_, Wh))
        return torch.add(F.elu(self.linear1(torch.add(Wh, h_prime))), F.elu(self.linear2(torch.cat((Wh, h_prime), dim=1))))

    def _adj_to_attention(self, adj, e):
        ND, NM = self.nd, self.nm
        adj_dm, adj_md, e_dm, e_md = adj[:ND, ND:], adj[ND:, :ND], e[:ND, ND:], e[ND:, :ND]
        n_nd, n_nm = self._a_adj(adj[:ND, :], self.a_adj_nd), self._a_adj(adj[ND:, :], self.a_adj_nm)
        neg = lambda x: -1e15 * torch.ones_like(x)
        k_dm = self._adj_knn(torch.where(adj_dm > 0, e_dm, neg(e_dm)), adj_dm, e_dm, n_nd)
        k_md = self._adj_knn(torch.where(adj_md > 0, e_md, neg(e_md)), adj_md, e_md, n_nm)
        return torch.cat((torch.cat((torch.zeros((ND, ND), device=adj.device), k_dm), dim=1),
                          torch.cat((k_md, torch.zeros((NM, NM), device=adj.device)), dim=1)), dim=0)

    def _a_adj(self, adj, adj_a):
        adj_n = torch.sum(adj, dim=1); adj_n[adj_n == 0] = 1
        return torch.mul(1 / torch.pow(adj_n, 3), torch.abs(torch.squeeze(adj_a))).int()

    def _adj_knn(self, adj_e, adj_bool, adj_all_att, adj_num):
        N, M = adj_e.shape
        dev = adj_e.device
        ass_sum = adj_bool.sum(dim=1).long()
        num_l = adj_num.long()
        le_mask = (ass_sum <= num_l)

        k = torch.where(le_mask, num_l - ass_sum, num_l)
        src_vals = torch.where(le_mask[:, None], adj_all_att, adj_e)
        vals_s, idx_s = torch.sort(src_vals, dim=1, descending=True)
        ranks = torch.arange(M, device=dev)[None, :].expand(N, M)
        keep_s = ranks < k[:, None]

        emp_all = torch.zeros_like(adj_e)
        emp_all.scatter_add_(1, idx_s, torch.where(keep_s, vals_s, torch.zeros_like(vals_s)))

        row_le = (num_l[:, None].to(adj_e.dtype) * adj_e) * adj_bool + emp_all
        row_gt = emp_all * adj_bool
        rows = torch.where(le_mask[:, None], row_le, row_gt)

        target_rows = torch.where(k > 0, k - 1, torch.arange(N, device=dev))
        matches = (target_rows[None, :] == torch.arange(N, device=dev)[:, None])
        has_match = matches.any(dim=1)
        last_idx = N - 1 - matches.flip(dims=[1]).long().argmax(dim=1)
        adj_knn = torch.zeros_like(adj_e)
        adj_knn[has_match] = rows[last_idx[has_match]]
        return adj_knn

class _RK_Gatmda(nn.Module):
    def __init__(self, in_feature, out_feature, hid, dropout, nheads, nd, nm):
        super().__init__()
        self.dropout, self.hid, self.nd = dropout, hid, nd
        self.bn = nn.BatchNorm1d(out_feature); self.kl = nn.KLDivLoss(reduction='batchmean')
        self.linear1, self.linear2, self.bn2 = nn.Linear(out_feature, 32), nn.Linear(32, 2), nn.BatchNorm1d(2)
        self.aggregation = nn.ModuleList([_RK_AggrLayer(in_feature, hid, dropout, nd, nm) for _ in range(nheads)])
        self.out_aggr = _RK_AggrLayer(hid, out_feature, dropout, nd, nm)
    def forward(self, adj, x, fea_pca):
        x = F.dropout(x, self.dropout, training=self.training)
        y = torch.zeros((self.nd + 292, self.hid), device=x.device)
        for a in self.aggregation: y = torch.add(y, a(adj, x))
        logits = self.bn(self.out_aggr(adj, F.dropout(y, self.dropout, training=self.training)))
        kl = self.kl(F.log_softmax(logits, dim=1), fea_pca)
        loss_var = torch.var(logits[:self.nd]) + torch.var(logits[self.nd:])
        U, V = logits[:self.nd], logits[self.nd:]
        uv = (-torch.abs(U[:, None, :] - V[None, :, :])).reshape(-1, U.shape[1])
        out = self.bn2(F.elu(self.linear2(F.dropout(F.elu(self.linear1(uv)), self.dropout, training=self.training))))
        return out, kl, loss_var

def run_rkgatmda(sp, ds, seed, protocol, dev):
    DATA = "external_data/RKGATMDA/rkgatmda/data/"
    dSim0 = np.loadtxt(DATA + "disease_similarity.txt")
    ND, NM = ds.nd, ds.nm
    their = {n: i for i, n in enumerate(sorted(ds.diseases, key=str.lower))}
    P = np.array([their[n] for n in ds.diseases])
    Afull = np.zeros((ND, NM)); Afull[P[ds.pos_d_all], ds.pos_m_all] = 1
    unk_flat = np.where(Afull.reshape(-1) == 0)[0]
    Atr = np.zeros((ND, NM)); Atr[P[sp['tr_pd']], sp['tr_pm']] = 1

    def gip(mat):
        sq = (mat ** 2).sum(1)
        lam = 1.0 / (np.mean(sq) + 1e-8)
        return np.exp(-lam * np.maximum(sq[:, None] + sq[None, :] - 2 * mat @ mat.T, 0))

    mat_for_sim = Afull if protocol == 'leaky' else Atr
    dG, mG = gip(mat_for_sim), gip(mat_for_sim.T)
    dS = dSim0.copy(); z = (dS == 0); dS[z] = dG[z]; dF = 0.5 * (dG + dS)
    feat = np.zeros((ND + NM, ND + NM)); feat[:ND, :ND] = dF; feat[ND:, ND:] = mG
    deg = feat.sum(1); deg[deg == 0] = np.inf; feat = feat / deg[:, None]
    comp = np.ones((ND, NM)) - Atr
    adj_fn = lambda B: np.vstack((np.hstack((np.zeros((ND, ND)), B)), np.hstack((B.T, np.zeros((NM, NM))))))
    adj_tr, adj_te = adj_fn(Atr), adj_fn(comp)

    torch.manual_seed(seed + sp['fold']); random.seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    rng = np.random.RandomState(seed * 10 + sp['fold'])
    pca = PCA(n_components=64)
    fea_pca = F.softmax(torch.tensor(pca.fit_transform(feat), dtype=torch.float32, device=dev), dim=1)
    fea, adj_tr_t, adj_te_t = (torch.tensor(a, dtype=torch.float32, device=dev) for a in (feat, adj_tr, adj_te))
    train_mask = torch.tensor(Atr.reshape(-1), dtype=torch.float32, device=dev); npos = int(Atr.sum())
    model = _RK_Gatmda(ND + NM, 64, 128, 0.3, 3, ND, NM).to(dev); sm = nn.Softmax(dim=1)
    for _ in range(400):
        neg = np.zeros(ND * NM); neg[rng.choice(unk_flat, npos, replace=False)] = 1
        neg_mask = torch.tensor(neg, dtype=torch.float32, device=dev)
        model.train(); out, kl, lv = model(adj_tr_t, fea, fea_pca); out = sm(out)
        loss = -(torch.dot(train_mask, torch.log(out[:, 1] + 1e-12)) + torch.dot(neg_mask, torch.log(out[:, 0] + 1e-12))) / (2 * npos) + kl + 0.01 * lv
        opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-2)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        S = sm(model(adj_te_t, fea, fea_pca)[0])[:, 1].detach().cpu().numpy().reshape(ND, NM)
    te_d, te_m = P[sp['te_pd']], sp['te_pm']; nd_, nm_ = P[sp['te_neg_d']], sp['te_neg_m']
    y = np.r_[np.ones(len(te_d)), np.zeros(len(nd_))]; s = np.r_[S[te_d, te_m], S[nd_, nm_]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

def run_task(task):
    method, protocol, seed, fold, force_device = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if force_device == "auto" else torch.device(force_device)

    from sgat_clmda_framework.config import Config
    from sgat_clmda_framework.data.dataset_loader import DatasetLoader
    ds = DatasetLoader(Config().data_path, 42)
    sp = ds.get_kfold_splits(5, shuffle_seed=seed)[fold]

    if dev.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    if method == "gcatcmda_lr1e5":
        auc, aupr = run_gcatcmda(sp, ds, seed, protocol, lr=1e-5, dev=dev)
    elif method == "gcatcmda_lr1e3":
        auc, aupr = run_gcatcmda(sp, ds, seed, protocol, lr=1e-3, dev=dev)
    elif method == "gatmda":
        auc, aupr = run_gatmda(sp, ds, seed, protocol, dev=dev)
    elif method == "madgan":
        auc, aupr = run_madgan(sp, ds, seed, protocol, dev=dev)
    elif method == "dbgcnmda":
        auc, aupr = run_dbgcnmda(sp, ds, seed, protocol, dev=dev)
    elif method == "rkgatmda":
        auc, aupr = run_rkgatmda(sp, ds, seed, protocol, dev=dev)
    else:
        raise ValueError(f"Unknown method: {method}")
    if dev.type == "cuda": torch.cuda.synchronize()
    return {"method": method, "protocol": protocol, "seed": seed, "fold": fold,
            "device": dev.type, "auc": auc, "aupr": aupr, "sec": time.perf_counter() - t0}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", type=str, required=True)
    parser.add_argument("--protocols", type=str, default="honest,leaky")
    parser.add_argument("--seeds", type=str, default="101,102,103,104,105,106,107,108,109,110")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="sgat_clmda_outputs/baselines_v2_raw.json")
    args = parser.parse_args()

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    protocols = [x.strip() for x in args.protocols.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}

    tasks = []
    for m in methods:
        for pr in protocols:
            for s in seeds:
                for f in range(5):
                    k = f"{m}|{pr}|{s}|{f}"
                    if k not in res:
                        tasks.append((m, pr, s, f, args.device))

    print(f"Queued {len(tasks)} pending baseline runs | workers={args.workers} | device={args.device}", flush=True)
    if not tasks:
        return

    done = 0
    if args.workers <= 1:
        for t in tasks:
            r = run_task(t)
            k = f"{r['method']}|{r['protocol']}|{r['seed']}|{r['fold']}"
            res[k] = r
            done += 1
            if done % 10 == 0 or done == len(tasks):
                with open(args.out, "w") as fp:
                    json.dump(res, fp, indent=1)
            print(f"[{done}/{len(tasks)}] ({r['device']}) {k}: AUC={r['auc']:.4f} AUPR={r['aupr']:.4f} ({r['sec']:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_task, t): t for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                k = f"{r['method']}|{r['protocol']}|{r['seed']}|{r['fold']}"
                res[k] = r
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    with open(args.out, "w") as fp:
                        json.dump(res, fp, indent=1)
                print(f"[{done}/{len(tasks)}] ({r['device']}) {k}: AUC={r['auc']:.4f} AUPR={r['aupr']:.4f} ({r['sec']:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
