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
from sklearn.metrics import roc_auc_score, average_precision_score
from concurrent.futures import ProcessPoolExecutor, as_completed

def _ev(sp, S):
    y = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
    s = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))

def _sdiv(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

def _rwr_homo(S, restart=0.3, iters=10):
    n = S.shape[0]
    W = _sdiv(S, S.sum(1, keepdims=True))
    P0 = np.eye(n)
    P = P0.copy()
    for _ in range(iters):
        P = (1.0 - restart) * (W @ P) + restart * P0
    return P.astype(np.float32)

# ==============================================================================
# 1. GCATCMDA exact paper replica (Jiang et al., Front. Microbiol. 2024)
# ==============================================================================
def _gcat_kernel(P):
    lam = 1.0 / (np.linalg.norm(P, axis=1).mean() + 1e-8)
    sq = (P ** 2).sum(1)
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
        h, Z = self.proj(x), []
        for g, a in zip(self.gcn, self.gat):
            h = F.elu(a(F.relu(g(h, ei)), ei))
            Z.append(h)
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
        return torch.sigmoid(zd @ zm.T), zdA, zdS, zmA, zmS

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
    ed, em = _gcat_edges(KD).to(dev), _gcat_edges(KM).to(dev)
    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    model = GCATCMDA_Replica(nd, nm).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    model.train()
    for _ in range(100):
        opt.zero_grad()
        S, zdA, zdS, zmA, zmS = model(H0t, G_ei, KDt, ed, KMt, em)
        loss = F.binary_cross_entropy(S[td, tm], ty) + 0.2 * (_grace_loss(zdA, zdS) + _grace_loss(zmA, zmS))
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model(H0t, G_ei, KDt, ed, KMt, em)[0].detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 2. GATMDA Paper Replica (Long et al., Brief. Bioinform. 2021)
# ==============================================================================
class BiInteractionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.2):
        super().__init__()
        self.heads = heads
        self.head_dim = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.att_l = nn.Parameter(torch.randn(heads, self.head_dim) * 0.1)
        self.att_r = nn.Parameter(torch.randn(heads, self.head_dim) * 0.1)
        self.talk_pre = nn.Linear(heads, heads, bias=False)
        self.talk_post = nn.Linear(heads, heads, bias=False)
        self.W1 = nn.Linear(in_dim, out_dim)
        self.W2 = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.drop = dropout

    def forward(self, x, adj_dense):
        n = x.shape[0]
        Wh = self.W(x).view(n, self.heads, self.head_dim)
        el = (Wh * self.att_l).sum(-1)
        er = (Wh * self.att_r).sum(-1)
        e = F.leaky_relu(el[:, None, :] + er[None, :, :], negative_slope=0.2)
        e = self.talk_pre(e)
        mask = (adj_dense > 0).unsqueeze(-1)
        e = e.masked_fill(~mask, -1e9)
        alpha = F.softmax(e, dim=1)
        alpha = self.talk_post(alpha)
        alpha = F.dropout(alpha, p=self.drop, training=self.training)
        neigh = torch.einsum("ijh,jhd->ihd", alpha, Wh).reshape(n, -1)
        self_proj = self.W1(x)
        bi_inter = self.W2(x * neigh) + self.W1(neigh)
        out = F.leaky_relu(self.ln(self_proj + bi_inter), negative_slope=0.2)
        return F.dropout(out, p=self.drop, training=self.training)

class GATMDA_Replica(nn.Module):
    def __init__(self, nd, nm, in_dim, hid=64, layers=2, heads=4, dropout=0.2):
        super().__init__()
        self.nd, self.nm = nd, nm
        self.proj = nn.Linear(in_dim, hid)
        self.layers = nn.ModuleList([BiInteractionLayer(hid, hid, heads=heads, dropout=dropout) for _ in range(layers)])
        self.imc_W = nn.Parameter(torch.eye(hid) * 0.5)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, adj):
        h = F.relu(self.proj(x))
        hs = [h]
        for layer in self.layers:
            h = layer(h, adj)
            hs.append(h)
        h_all = sum(hs) / len(hs)
        zd, zm = h_all[:self.nd], h_all[self.nd:]
        logits = (zd @ self.imc_W @ zm.T) / np.sqrt(zd.shape[1]) + self.bias
        return torch.sigmoid(logits)

def run_gatmda(sp, ds, seed, protocol, dev):
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr']
    SD, SM = SE.compute_full_similarities(ds.A) if protocol == 'leaky' else SE.compute_fold_similarities(A)
    n = nd + nm
    X = np.zeros((n, n), np.float32)
    X[:nd, :nd] = SD; X[nd:, nd:] = SM; X[:nd, nd:] = A; X[nd:, :nd] = A.T
    adj = np.eye(n, dtype=np.float32)
    adj[:nd, nd:] = A; adj[nd:, :nd] = A.T
    adj[:nd, :nd] = np.maximum(adj[:nd, :nd], (SD >= 0.3).astype(np.float32))
    adj[nd:, nd:] = np.maximum(adj[nd:, nd:], (SM >= 0.3).astype(np.float32))

    rng = np.random.RandomState(seed * 10 + sp['fold'])
    n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    Xt, adjt = torch.tensor(X, device=dev), torch.tensor(adj, device=dev)
    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    model = GATMDA_Replica(nd, nm, n, hid=64, layers=2, heads=4, dropout=0.2).to(dev)
    opt = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    model.train()
    for _ in range(150):
        opt.zero_grad()
        S = model(Xt, adjt)
        loss = F.binary_cross_entropy(S[td, tm], ty)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model(Xt, adjt).detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 3. MADGAN Paper Replica (Hu et al., Front. Microbiol. 2023)
# ==============================================================================
class MADGAN_Generator(nn.Module):
    def __init__(self, in_dim, hid=128, out_dim=64, dropout=0.3):
        super().__init__()
        self.gcn1 = GCNConv(in_dim, hid)
        self.gcn2 = GCNConv(hid, hid)
        self.gcn3 = GCNConv(hid, out_dim)
        self.w_layers = nn.Parameter(torch.ones(3) / 3.0)
        self.proj1 = nn.Linear(hid, out_dim)
        self.proj2 = nn.Linear(hid, out_dim)
        self.ln_d = nn.LayerNorm(out_dim)
        self.ln_m = nn.LayerNorm(out_dim)
        self.W = nn.Parameter(torch.eye(out_dim) * 0.5)
        self.bias = nn.Parameter(torch.zeros(1))
        self.drop = dropout

    def forward(self, x, ei, nd):
        h1 = F.dropout(F.relu(self.gcn1(x, ei)), p=self.drop, training=self.training)
        h2 = F.dropout(F.relu(self.gcn2(h1, ei)) + h1, p=self.drop, training=self.training)
        h3 = F.dropout(F.relu(self.gcn3(h2, ei)), p=self.drop, training=self.training)
        w = F.softmax(self.w_layers, dim=0)
        z = w[0] * self.proj1(h1) + w[1] * self.proj2(h2) + w[2] * h3
        zd, zm = self.ln_d(z[:nd]), self.ln_m(z[nd:])
        logits = (zd @ self.W @ zm.T) / np.sqrt(zd.shape[1]) + self.bias
        return torch.sigmoid(logits), z

class MADGAN_Discriminator(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim * 2, 64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, zd, zm):
        return self.net(torch.cat([zd, zm], dim=-1)).squeeze(-1)

def run_madgan(sp, ds, seed, protocol, dev):
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    from sgat_clmda_framework.data.graph_builder import GraphBuilder
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr']
    SD, SM = SE.compute_full_similarities(ds.A) if protocol == 'leaky' else SE.compute_fold_similarities(A)
    X, ei = GraphBuilder.build_hetero_network(A, SD, SM, 0.3)
    X, ei = X.to(dev), ei.to(dev)

    rng = np.random.RandomState(seed * 10 + sp['fold'])
    n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    pos_d_t = torch.tensor(sp['tr_pd'], dtype=torch.long, device=dev)
    pos_m_t = torch.tensor(sp['tr_pm'], dtype=torch.long, device=dev)

    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    G = MADGAN_Generator(nd + nm).to(dev)
    D = MADGAN_Discriminator(64).to(dev)
    opt_G = optim.Adam(G.parameters(), lr=0.002, weight_decay=1e-4)
    opt_D = optim.Adam(D.parameters(), lr=0.001, weight_decay=1e-4)

    for _ in range(120):
        G.train(); D.train()
        with torch.no_grad():
            S_g, z_g = G(X, ei, nd)
        neg_pick = rng.choice(len(ds.neg_d_all), len(pos_d_t), replace=False)
        fd_t = torch.tensor(ds.neg_d_all[neg_pick], dtype=torch.long, device=dev)
        fm_t = torch.tensor(ds.neg_m_all[neg_pick], dtype=torch.long, device=dev)
        zd_g, zm_g = z_g[:nd], z_g[nd:]
        d_real = D(zd_g[pos_d_t], zm_g[pos_m_t])
        d_fake = D(zd_g[fd_t], zm_g[fm_t])
        loss_D = F.binary_cross_entropy(d_real, torch.ones_like(d_real)) + F.binary_cross_entropy(d_fake, torch.zeros_like(d_fake))
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()

        S_g, z_g = G(X, ei, nd)
        zd_g, zm_g = z_g[:nd], z_g[nd:]
        d_gen = D(zd_g[fd_t], zm_g[fm_t])
        loss_bce = F.binary_cross_entropy(S_g[td, tm], ty)
        loss_adv = F.binary_cross_entropy(d_gen, torch.ones_like(d_gen))
        loss_G = loss_bce + 0.1 * loss_adv
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    G.eval()
    with torch.no_grad():
        S, _ = G(X, ei, nd)
        S = S.detach().cpu().numpy()
    return _ev(sp, S)

# ==============================================================================
# 4. DBGCNMDA Paper Replica (Chen et al., J. Cell. Mol. Med. 2024)
# ==============================================================================
class DBGCNMDA_Replica(nn.Module):
    def __init__(self, nd, nm, feat_dim, hid=128, out_dim=64, dropout=0.3):
        super().__init__()
        self.nd, self.nm = nd, nm
        self.proj = nn.Linear(feat_dim, hid)
        self.g_conv1 = GCNConv(hid, hid)
        self.g_conv2 = GCNConv(hid, out_dim)
        self.l_conv1 = GCNConv(hid, hid)
        self.l_conv2 = GCNConv(hid, out_dim)
        self.fuse = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
        self.W = nn.Parameter(torch.eye(out_dim) * 0.5)
        self.bias = nn.Parameter(torch.zeros(1))
        self.drop = dropout

    def forward(self, x, ei_global, ei_local):
        h0 = F.relu(self.proj(x))
        hg = F.dropout(F.relu(self.g_conv1(h0, ei_global)), p=self.drop, training=self.training)
        hg = self.g_conv2(hg, ei_global)
        hl = F.dropout(F.relu(self.l_conv1(h0, ei_local)), p=self.drop, training=self.training)
        hl = self.l_conv2(hl, ei_local)
        z = self.fuse(torch.cat([hg, hl], dim=-1))
        zd, zm = z[:self.nd], z[self.nd:]
        return torch.sigmoid((zd @ self.W @ zm.T) / np.sqrt(zd.shape[1]) + self.bias)

def run_dbgcnmda(sp, ds, seed, protocol, dev):
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    from sgat_clmda_framework.data.graph_builder import GraphBuilder
    nd, nm = ds.nd, ds.nm
    A = sp['A_tr']
    SD, SM = SE.compute_full_similarities(ds.A) if protocol == 'leaky' else SE.compute_fold_similarities(A)
    SD_rwr = _rwr_homo(SD, restart=0.3, iters=10)
    SM_rwr = _rwr_homo(SM, restart=0.3, iters=10)
    X_g, ei_global = GraphBuilder.build_hetero_network(A, SD_rwr, SM_rwr, threshold=0.2)
    _, ei_local = GraphBuilder.build_hetero_network(A, SD, SM, threshold=0.5)
    X_g, ei_global, ei_local = X_g.to(dev), ei_global.to(dev), ei_local.to(dev)

    rng = np.random.RandomState(seed * 10 + sp['fold'])
    n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    torch.manual_seed(seed + sp['fold'])
    if dev.type == "cuda": torch.cuda.manual_seed_all(seed + sp['fold'])
    model = DBGCNMDA_Replica(nd, nm, nd + nm).to(dev)
    opt = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    model.train()
    for _ in range(120):
        opt.zero_grad()
        S = model(X_g, ei_global, ei_local)
        loss = F.binary_cross_entropy(S[td, tm], ty)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model(X_g, ei_global, ei_local).detach().cpu().numpy()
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
