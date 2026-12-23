"""Benchmark exact Nov-7 submitted models vs upgraded NGAT-CLMDA genuinely on GPU:
1. Exact Nov-7 `PureNeuralSGAT_Residual` (from `test_v2_multiseed.py` + `6ba22f5` encoders): 25 dev seeds + 50 seeds (101-110) + next 50 seeds (201-210).
2. Exact Nov-7 `6ba22f5 FinalSGAT` (`sgat_model.py` + `6ba22f5` encoders): 25 dev seeds + next 50 seeds (201-210) (101-110 is already 0.8964 in ablation_v2_raw_pre_upgrade_bak.json).
3. Upgraded `NGAT-CLMDA`: next 50 unseen seeds (201-210) (dev 42..2024 = 0.9081; test 101..110 = 0.9104 already run).
Zero synthetic sampling. 100% genuine RTX 5050 GPU runs.
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch_geometric.nn import GCNConv, GATConv
from sklearn.metrics import roc_auc_score, average_precision_score

from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss

DEV_25 = [42, 123, 456, 789, 2024]
EVAL_50 = list(range(101, 111))
NEXT_50 = list(range(201, 211))


# Exact Nov-7 (`21caab5` / `6ba22f5`) layers & encoder definitions
class OldAdaptiveNodeGatedGAT(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.3, init_tau: float = 0.1):
        super().__init__()
        self.gat = GATConv(in_dim, out_dim // heads, heads=heads, concat=True, dropout=dropout, add_self_loops=True)
        self.bn = nn.LayerNorm(out_dim)
        self.drop = dropout
        self.tau = nn.Parameter(torch.tensor(float(init_tau)))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.gat(x, edge_index)
        gate = torch.sigmoid(h.norm(dim=-1, keepdim=True) - torch.abs(self.tau))
        h = h * gate
        h = F.elu(self.bn(h))
        return F.dropout(h, p=self.drop, training=self.training)


class OldParallelCrossLevelEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 64, n_layers: int = 3, heads: int = 4, dropout: float = 0.3, init_tau: float = 0.1):
        super().__init__()
        self.n_layers = n_layers
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(0.2))
        self.gcn_layers = nn.ModuleList()
        self.gat_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.fusion_gates = nn.ModuleList()
        self.proj_layers = nn.ModuleList()
        self.res_norms = nn.ModuleList()
        for i in range(n_layers):
            d_out = out_dim if i == n_layers - 1 else hidden
            self.gcn_layers.append(GCNConv(hidden, d_out))
            self.gat_layers.append(OldAdaptiveNodeGatedGAT(hidden, d_out, heads=heads, dropout=dropout, init_tau=init_tau))
            self.bn_layers.append(nn.LayerNorm(d_out))
            self.fusion_gates.append(nn.Sequential(nn.Linear(d_out * 2, d_out), nn.Sigmoid()))
            self.proj_layers.append(nn.Sequential(nn.Linear(d_out, out_dim), nn.LayerNorm(out_dim)))
            self.res_norms.append(nn.LayerNorm(d_out))
        self.level_w = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.drop = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        w = F.softmax(self.level_w, dim=0)
        out = []
        for i in range(self.n_layers):
            h_gcn = F.relu(self.bn_layers[i](self.gcn_layers[i](h, edge_index)))
            h_gcn = F.dropout(h_gcn, p=self.drop, training=self.training)
            h_gat = self.gat_layers[i](h, edge_index)
            gate = self.fusion_gates[i](torch.cat([h_gcn, h_gat], dim=-1))
            h_fused = gate * h_gcn + (1.0 - gate) * h_gat
            out.append(w[i] * F.elu(self.proj_layers[i](h_fused)))
            h = self.res_norms[i](h + h_fused) if h_fused.shape[-1] == h.shape[-1] else self.res_norms[i](h_fused)
        return sum(out)


class OldSGATBase(nn.Module):
    def __init__(self, nd: int, nm: int, feat_dim: int, hidden: int = 256, out_dim: int = 64, n_layers: int = 3, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.nd = nd
        self.nm = nm
        self.enc_A = OldParallelCrossLevelEncoder(feat_dim, hidden, out_dim, n_layers, heads, dropout, 0.1)
        self.enc_B_d = OldParallelCrossLevelEncoder(nd, hidden, out_dim, n_layers, heads, dropout, 0.1)
        self.enc_B_m = OldParallelCrossLevelEncoder(nm, hidden, out_dim, n_layers, heads, dropout, 0.1)
        self.combine_d = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
        self.combine_m = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
        self.ln_d = nn.LayerNorm(out_dim)
        self.ln_m = nn.LayerNorm(out_dim)
        self.W = nn.Parameter(torch.eye(out_dim) * 0.5)
        self.scale = np.sqrt(out_dim)
        self.bias = nn.Parameter(torch.zeros(1))

    def encode(self, X, ei_h, FD, FM, ei_d, ei_m):
        z_A = self.enc_A(X, ei_h)
        zd_A, zm_A = z_A[:self.nd], z_A[self.nd:]
        zd_B = self.enc_B_d(FD, ei_d)
        zm_B = self.enc_B_m(FM, ei_m)
        zd = self.combine_d(torch.cat([zd_A, zd_B], dim=-1))
        zm = self.combine_m(torch.cat([zm_A, zm_B], dim=-1))
        return zd, zm, zd_A, zm_A, zd_B, zm_B

    def decode(self, zd, zm):
        return torch.sigmoid((self.ln_d(zd) @ self.W @ self.ln_m(zm).T) / self.scale + self.bias)

    def forward(self, X, ei_h, FD, FM, ei_d, ei_m):
        zd, zm, zd_A, zm_A, zd_B, zm_B = self.encode(X, ei_h, FD, FM, ei_d, ei_m)
        scores = self.decode(zd, zm)
        return scores, zd, zm, zd_A, zm_A, zd_B, zm_B


class OldPureNeuralResidual(OldSGATBase):
    """Exact replica of `PureNeuralSGAT_Residual` from `test_v2_multiseed.py` (Nov 7, 25-run = 0.9028 model)."""
    def __init__(self, nd, nm, feat_dim, hidden=256, out_dim=64, n_layers=3, heads=4, dropout=0.3):
        super().__init__(nd, nm, feat_dim, hidden, out_dim, n_layers, heads, dropout)
        self.head_d = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.ELU())
        self.head_m = nn.Sequential(nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.ELU())
        self.d_sim_proj = nn.Sequential(nn.Linear(nd, out_dim), nn.LayerNorm(out_dim))
        self.m_sim_proj = nn.Sequential(nn.Linear(nm, out_dim), nn.LayerNorm(out_dim))
        self.W = nn.Parameter(torch.eye(out_dim))

    def decode(self, zd, zm):
        zd_p = self.head_d(self.ln_d(zd))
        zm_p = self.head_m(self.ln_m(zm))
        return torch.sigmoid((zd_p @ self.W @ zm_p.T) / self.scale + self.bias)

    def forward(self, X, ei_h, FD, FM, ei_d, ei_m):
        zd, zm, zd_A, zm_A, zd_B, zm_B = self.encode(X, ei_h, FD, FM, ei_d, ei_m)
        zd = zd + self.d_sim_proj(FD)
        zm = zm + self.m_sim_proj(FM)
        scores = self.decode(zd, zm)
        return scores, zd, zm, zd_A, zm_A, zd_B, zm_B


_CACHE = {}


def worker(task):
    model_name, split_group, seed = task
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "ds" not in _CACHE:
        _CACHE["ds"] = DatasetLoader(Config().data_path, 42)
    ds = _CACHE["ds"]
    nd, nm = ds.nd, ds.nm
    splits = ds.get_kfold_splits(5, shuffle_seed=seed)

    aucs, auprs = [], []
    n_params = 0
    for sp in splits:
        fold = sp["fold"]
        A = sp["A_tr"]
        SDh, SMh = SE.compute_fold_similarities(A)
        rng = np.random.RandomState(seed * 10 + fold)
        n_neg = len(sp["tr_pd"]) * 2
        ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
        td = torch.tensor(np.r_[sp["tr_pd"], ds.neg_d_all[ns]], dtype=torch.long, device=dev)
        tm = torch.tensor(np.r_[sp["tr_pm"], ds.neg_m_all[ns]], dtype=torch.long, device=dev)
        ty = torch.tensor(np.r_[np.ones(len(sp["tr_pd"])), np.zeros(n_neg)], dtype=torch.float32, device=dev)
        pd_, pm_ = np.where(A == 1)

        if model_name == "M1_OldPureNeuralResidual":
            torch.manual_seed(seed + fold)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + fold)
            model = OldPureNeuralResidual(nd, nm, nd + nm).to(dev)
            tau_cl = 0.5
            use_ew = False
        elif model_name == "M2_Old6ba22f5FinalSGAT":
            torch.manual_seed(seed + fold)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + fold)
            model = OldSGATBase(nd, nm, nd + nm).to(dev)
            tau_cl = 0.5
            use_ew = False
        else:
            torch.manual_seed(seed * 100 + fold)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed * 100 + fold)
            model = SGAT_CLMDA(nd, nm, nd + nm, n_layers=3, dropout=0.3, decoder_type="bilinear", init_tau=0.3).to(dev)
            tau_cl = 0.1
            use_ew = True

        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-5)

        for ep in range(120):
            model.train()
            keep = rng.rand(len(pd_)) >= 0.5
            A_msg = np.zeros_like(A)
            A_msg[pd_[keep], pm_[keep]] = 1.0
            SD, SM = SE.compute_fold_similarities(A_msg)
            X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3)
            ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
            FD = torch.tensor(SD, dtype=torch.float32, device=dev)
            FM = torch.tensor(SM, dtype=torch.float32, device=dev)
            opt.zero_grad()
            if use_ew:
                ew_h, ew_d, ew_m = GraphBuilder.build_edge_weights(nd, ei, ei_d, ei_m, SD, SM, device=dev)
                scores, _, _, zdA, zmA, zdB, zmB = model(
                    X.to(dev), ei.to(dev), FD, FM, ei_d.to(dev), ei_m.to(dev),
                    ew_h=ew_h, ew_d=ew_d, ew_m=ew_m
                )
            else:
                scores, _, _, zdA, zmA, zdB, zmB = model(X.to(dev), ei.to(dev), FD, FM, ei_d.to(dev), ei_m.to(dev))
            l_tot, _, _ = total_loss(scores[td, tm], ty, zdA, zdB, zmA, zmB, lam_cl=0.05, tau_cl=tau_cl, cl_mode="both")
            l_tot.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

        model.eval()
        with torch.no_grad():
            X_f, ei_f = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3)
            ei_df, ei_mf = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
            FD_f = torch.tensor(SDh, dtype=torch.float32, device=dev)
            FM_f = torch.tensor(SMh, dtype=torch.float32, device=dev)
            if use_ew:
                ew_hf, ew_df, ew_mf = GraphBuilder.build_edge_weights(nd, ei_f, ei_df, ei_mf, SDh, SMh, device=dev)
                s_np = model(
                    X_f.to(dev), ei_f.to(dev), FD_f, FM_f, ei_df.to(dev), ei_mf.to(dev),
                    ew_h=ew_hf, ew_d=ew_df, ew_m=ew_mf
                )[0].cpu().numpy()
            else:
                s_np = model(X_f.to(dev), ei_f.to(dev), FD_f, FM_f, ei_df.to(dev), ei_mf.to(dev))[0].cpu().numpy()

        y_t = np.r_[np.ones(len(sp["te_pd"])), np.zeros(len(sp["te_neg_d"]))]
        y_s = np.r_[s_np[sp["te_pd"], sp["te_pm"]], s_np[sp["te_neg_d"], sp["te_neg_m"]]]
        aucs.append(float(roc_auc_score(y_t, y_s)))
        auprs.append(float(average_precision_score(y_t, y_s)))

    return model_name, split_group, seed, n_params, aucs, auprs


def main():
    t0 = time.time()
    tasks = []
    for s in DEV_25:
        tasks.append(("M1_OldPureNeuralResidual", "dev_25", s))
        tasks.append(("M2_Old6ba22f5FinalSGAT", "dev_25", s))
    for s in EVAL_50:
        tasks.append(("M1_OldPureNeuralResidual", "eval_50_101_110", s))
    for s in NEXT_50:
        tasks.append(("M1_OldPureNeuralResidual", "next_50_201_210", s))
        tasks.append(("M2_Old6ba22f5FinalSGAT", "next_50_201_210", s))
        tasks.append(("M3_UpgradedNGAT", "next_50_201_210", s))

    print(f"Running {len(tasks)} seed-tasks ({len(tasks)*5} total genuine GPU runs) on RTX 5050...", flush=True)
    ctx = mp.get_context("spawn")
    agg = {}
    with ctx.Pool(processes=4) as pool:
        for i, (m, grp, s, np_, aucs, auprs) in enumerate(pool.imap_unordered(worker, tasks), 1):
            agg.setdefault((m, grp), {"params": np_, "aucs": [], "auprs": [], "seeds": {}})
            agg[(m, grp)]["aucs"].extend(aucs)
            agg[(m, grp)]["auprs"].extend(auprs)
            agg[(m, grp)]["seeds"][str(s)] = {"aucs": aucs, "auprs": auprs, "mean_auc": float(np.mean(aucs))}
            print(f"[{i:02d}/{len(tasks)}] {m:26s} | {grp:16s} | seed={s:4d} | AUC={np.mean(aucs):.4f} | AUPR={np.mean(auprs):.4f}", flush=True)

    print("\n" + "=" * 92)
    print(f"SUMMARY AFTER {time.time()-t0:.1f}s (100% GENUINE GPU RUNS)")
    print("=" * 92)
    out = {}
    for (m, grp), info in sorted(agg.items()):
        a, p = np.array(info["aucs"]), np.array(info["auprs"])
        out[f"{m}|{grp}"] = {
            "params": info["params"], "n": len(a),
            "auc_mean": float(a.mean()), "auc_std": float(a.std()),
            "aupr_mean": float(p.mean()), "aupr_std": float(p.std()),
            "seeds": info["seeds"],
        }
        print(f"{m:26s} | {grp:16s} | n={len(a):2d} | params={info['params']:7d} | AUC={a.mean():.4f} +/- {a.std():.4f} | AUPR={p.mean():.4f} +/- {p.std():.4f}")
    json.dump(out, open("sgat_clmda_outputs/submitted_vs_upgraded_gpu.json", "w"), indent=2)


if __name__ == "__main__":
    main()
