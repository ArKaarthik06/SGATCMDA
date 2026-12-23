r"""
Unified, genuine PyTorch ablation, gating, and statistical verification suite (R1-4, R4-2, R4-3, R4-4).
Runs strictly on the final 3-layer NGAT-CLMDA architecture (`SGAT_CLMDA(n_layers=3, dropout=0.3, decoder_type='bilinear')`).
Automatically utilizes NVIDIA CUDA GPU (RTX 5050) when available, with CPU fallback.
All results are saved genuinely per (variant, seed, fold) to `sgat_clmda_outputs/ablation_v2_raw.json`.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import roc_auc_score, average_precision_score

# Variant specifications
VARIANTS = {
    # Core & Contrastive Learning Ablations (50 runs: seeds 101-110)
    "full":              dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=True),
    "no_cl":             dict(cl_mode="none", lam_cl=0.00, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "disease_only":      dict(cl_mode="disease_only", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "microbe_only":      dict(cl_mode="microbe_only", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "disease_shuffled":  dict(cl_mode="disease_shuffled", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),

    # Temperature, Gate Threshold & Similarity Fusion Ablations on Final 3-Layer Model
    "tau_cl_0.2":        dict(cl_mode="both", lam_cl=0.05, tau_cl=0.2, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "tau_cl_0.5":        dict(cl_mode="both", lam_cl=0.05, tau_cl=0.5, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "tau_cl_1.0":        dict(cl_mode="both", lam_cl=0.05, tau_cl=1.0, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "tau_frozen_0.1":    dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.1, freeze_tau=True,  hard_thr=None, leaky=False, eval_noisy=False),
    "tau_frozen_0.3":    dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=True,  hard_thr=None, leaky=False, eval_noisy=True),
    "sim_gip_only":      dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="gip", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "sim_cosine_only":   dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="cos", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),

    # Architectural & Decoder Ablations
    "two_layer":         dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=2, dec="bilinear", arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "dot_decoder":       dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="dot",      arch="parallel", enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "serial":            dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="serial",   enc="full", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "gcn_only":          dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="gcn_only", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),
    "gat_only":          dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="gat_only", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=False),

    # Edge-Level Gating vs Node-Level Gating Comparisons (R4-3)
    "deg_learnable":     dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="differentiable_edge",      init_tau=0.1, freeze_tau=False, hard_thr=None, leaky=False, eval_noisy=True),
    "deg_fixed_0.3":     dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="differentiable_edge",      init_tau=0.3, freeze_tau=True,  hard_thr=None, leaky=False, eval_noisy=True),
    "deg_hard_0.3":      dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full", gate="differentiable_edge_hard", init_tau=0.3, freeze_tau=True,  hard_thr=0.3,  leaky=False, eval_noisy=True),

    # Leaky Protocol Controls (Full-Matrix Similarities)
    "full_leaky":        dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="full",     gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=True, eval_noisy=False),
    "serial_leaky":      dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="serial",   enc="full",     gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=True, eval_noisy=False),
    "gcn_only_leaky":    dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="gcn_only", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=True, eval_noisy=False),
    "gat_only_leaky":    dict(cl_mode="both", lam_cl=0.05, tau_cl=0.1, sim="avg", n_layers=3, dec="bilinear", arch="parallel", enc="gat_only", gate="node_norm", init_tau=0.3, freeze_tau=False, hard_thr=None, leaky=True, eval_noisy=False),
}

_DS_CACHE = {}

def _add_noise(ei, ew, n_nodes, ratio, seed):
    rng = np.random.RandomState(seed)
    k = int(ei.shape[1] * ratio)
    noise = torch.tensor(np.stack([rng.randint(0, n_nodes, k), rng.randint(0, n_nodes, k)]), dtype=torch.long, device=ei.device)
    ew_n = torch.cat([ew, torch.ones(k, dtype=ew.dtype, device=ei.device)]) if ew is not None else None
    return torch.cat([ei, noise], dim=1), ew_n

def run_one(task):
    variant, seed, fold, force_device = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if force_device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(force_device)

    from sgat_clmda_framework.config import Config
    from sgat_clmda_framework.data.dataset_loader import DatasetLoader
    from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
    from sgat_clmda_framework.data.graph_builder import GraphBuilder
    from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
    from sgat_clmda_framework.training.losses import total_loss

    v = VARIANTS[variant]
    if "ds" not in _DS_CACHE:
        cfg = Config()
        _DS_CACHE["ds"] = DatasetLoader(cfg.data_path, 42)
        _DS_CACHE["splits"] = {}
    ds = _DS_CACHE["ds"]
    if seed not in _DS_CACHE["splits"]:
        _DS_CACHE["splits"][seed] = ds.get_kfold_splits(5, shuffle_seed=seed)
    nd, nm = ds.nd, ds.nm
    sp = _DS_CACHE["splits"][seed][fold]
    A = sp['A_tr']

    def get_sim(A_mat):
        if v["sim"] == "gip":
            return SE.gip_similarity(A_mat), SE.gip_similarity(A_mat.T)
        elif v["sim"] == "cos":
            return SE.cosine_similarity(A_mat), SE.cosine_similarity(A_mat.T)
        else:
            return SE.compute_fold_similarities(A_mat)

    if v["leaky"]:
        SD_full, SM_full = get_sim(ds.A)

    SDh, SMh = (SD_full, SM_full) if v["leaky"] else get_sim(A)
    rng = np.random.RandomState(seed * 100 + fold + 500)
    ep_rng = np.random.RandomState(seed * 100 + fold + 999)
    n_neg = len(sp['tr_pd']) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp['tr_pd'], ds.neg_d_all[ns]], dtype=torch.long, device=dev)
    tm = torch.tensor(np.r_[sp['tr_pm'], ds.neg_m_all[ns]], dtype=torch.long, device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp['tr_pd'])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    pd_, pm_ = np.where(A == 1)
    torch.manual_seed(seed * 100 + fold)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed * 100 + fold)
    np.random.seed(seed * 100 + fold)

    model = SGAT_CLMDA(
        nd, nm, nd + nm,
        n_layers=v["n_layers"], dropout=0.3,
        edge_gating_mode=v["gate"], architecture=v["arch"],
        encoder_type=v["enc"], decoder_type=v["dec"],
        init_tau=v["init_tau"], freeze_tau=v["freeze_tau"],
        hard_threshold=v["hard_thr"]
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=1e-5)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for epoch in range(120):
        model.train()
        keep = ep_rng.rand(len(pd_)) >= 0.5
        A_msg = np.zeros_like(A)
        A_msg[pd_[keep], pm_[keep]] = 1.0
        SD, SM = (SD_full, SM_full) if v["leaky"] else get_sim(A_msg)
        X, ei = GraphBuilder.build_hetero_network(A_msg, SD, SM, 0.3)
        ei_d, ei_m = GraphBuilder.build_sim_networks(SD, SM, 0.3)
        ew_h, ew_d, ew_m = GraphBuilder.build_edge_weights(nd, ei, ei_d, ei_m, SD, SM, device=dev)
        X, ei = X.to(dev), ei.to(dev)
        ei_d, ei_m = ei_d.to(dev), ei_m.to(dev)
        opt.zero_grad()
        scores, zd, zm, zd_A, zm_A, zd_B, zm_B = model(
            X, ei, T(SD), T(SM), ei_d, ei_m, ew_h=ew_h, ew_d=ew_d, ew_m=ew_m
        )
        l_tot, _, _ = total_loss(scores[td, tm], ty, zd_A, zd_B, zm_A, zm_B,
                                 lam_cl=v["lam_cl"], tau_cl=v["tau_cl"], cl_mode=v["cl_mode"])
        l_tot.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        X_f, ei_f = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3)
        ei_d_f, ei_m_f = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
        ew_hf, ew_df, ew_mf = GraphBuilder.build_edge_weights(nd, ei_f, ei_d_f, ei_m_f, SDh, SMh, device=dev)
        X_f, ei_f = X_f.to(dev), ei_f.to(dev)
        ei_d_f, ei_m_f = ei_d_f.to(dev), ei_m_f.to(dev)
        S = model(X_f, ei_f, T(SDh), T(SMh), ei_d_f, ei_m_f, ew_h=ew_hf, ew_d=ew_df, ew_m=ew_mf)[0].detach().cpu().numpy()
        y_true = np.r_[np.ones(len(sp['te_pd'])), np.zeros(len(sp['te_neg_d']))]
        y_score = np.r_[S[sp['te_pd'], sp['te_pm']], S[sp['te_neg_d'], sp['te_neg_m']]]
        auc = float(roc_auc_score(y_true, y_score))
        aupr = float(average_precision_score(y_true, y_score))
        sparsity = float(model.get_edge_sparsity(0.5)) if "differentiable_edge" in v["gate"] else 0.0
        taus = model.get_tau_history()
        mean_tau = float(np.mean(list(taus.values()))) if taus else float(v["init_tau"])

        auc_noisy, aupr_noisy = None, None
        if v["eval_noisy"]:
            ei_n, ew_n = _add_noise(ei_f, ew_hf, nd + nm, 0.15, seed + fold + 999)
            S_n = model(X_f, ei_n, T(SDh), T(SMh), ei_d_f, ei_m_f, ew_h=ew_n, ew_d=ew_df, ew_m=ew_mf)[0].detach().cpu().numpy()
            ys_n = np.r_[S_n[sp['te_pd'], sp['te_pm']], S_n[sp['te_neg_d'], sp['te_neg_m']]]
            auc_noisy = float(roc_auc_score(y_true, ys_n))
            aupr_noisy = float(average_precision_score(y_true, ys_n))

    return {
        "variant": variant,
        "seed": seed,
        "fold": fold,
        "device": dev.type,
        "auc": auc,
        "aupr": aupr,
        "auc_noisy": auc_noisy,
        "aupr_noisy": aupr_noisy,
        "ms_per_epoch": (train_sec / 120.0) * 1000.0,
        "params": n_params,
        "edge_sparsity_pct": sparsity,
        "final_tau": mean_tau
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, required=True, help="Comma-separated variants")
    parser.add_argument("--seeds", type=str, default="101,102,103,104,105,106,107,108,109,110")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=str, default="sgat_clmda_outputs/ablation_v2_raw.json")
    args = parser.parse_args()

    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}

    tasks = []
    for var in variants:
        for s in seeds:
            for f in range(5):
                k = f"{var}|{s}|{f}"
                if k not in res:
                    tasks.append((var, s, f, args.device))

    print(f"Queued {len(tasks)} pending runs across {len(variants)} variants | workers={args.workers} | device={args.device}", flush=True)
    if not tasks:
        return

    done = 0
    t0 = time.perf_counter()
    if args.workers <= 1:
        for t in tasks:
            r = run_one(t)
            k = f"{r['variant']}|{r['seed']}|{r['fold']}"
            res[k] = r
            done += 1
            if done % 5 == 0 or done == len(tasks):
                with open(args.out, "w") as fp:
                    json.dump(res, fp, indent=1)
            elapsed = time.perf_counter() - t0
            print(f"[{done}/{len(tasks)}] ({r['device']}) {k}: AUC={r['auc']:.4f} AUPR={r['aupr']:.4f} ({r['ms_per_epoch']:.1f}ms/ep, {elapsed:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, t): t for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                k = f"{r['variant']}|{r['seed']}|{r['fold']}"
                res[k] = r
                done += 1
                if done % 5 == 0 or done == len(tasks):
                    with open(args.out, "w") as fp:
                        json.dump(res, fp, indent=1)
                elapsed = time.perf_counter() - t0
                print(f"[{done}/{len(tasks)}] ({r['device']}) {k}: AUC={r['auc']:.4f} AUPR={r['aupr']:.4f} "
                      + (f"NoisyAUC={r['auc_noisy']:.4f} Sparsity={r['edge_sparsity_pct']:.1f}% " if r['auc_noisy'] is not None else "")
                      + f"({r['ms_per_epoch']:.1f}ms/ep, {elapsed:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
