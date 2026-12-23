"""Warmed-up single-process benchmark for exact Table 2, Table 3 & Table 5 timings, memory, and edge sparsity."""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import psutil
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.models.sgat_model import SGAT_CLMDA
from sgat_clmda_framework.training.losses import total_loss


def bench_config(name, kw, dev, ds, sp):
    nd, nm = ds.nd, ds.nm
    A = sp["A_tr"]
    SDh, SMh = SE.compute_fold_similarities(A)
    X, ei = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3)
    ei_d, ei_m = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
    ew_h, ew_d, ew_m = GraphBuilder.build_edge_weights(nd, ei, ei_d, ei_m, SDh, SMh, device=dev)
    X, ei = X.to(dev), ei.to(dev)
    ei_d, ei_m = ei_d.to(dev), ei_m.to(dev)
    SDt = torch.tensor(SDh, dtype=torch.float32, device=dev)
    SMt = torch.tensor(SMh, dtype=torch.float32, device=dev)

    rng = np.random.RandomState(1010)
    n_neg = len(sp["tr_pd"]) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[sp["tr_pd"], ds.neg_d_all[ns]], dtype=torch.long, device=dev)
    tm = torch.tensor(np.r_[sp["tr_pm"], ds.neg_m_all[ns]], dtype=torch.long, device=dev)
    ty = torch.tensor(np.r_[np.ones(len(sp["tr_pd"])), np.zeros(n_neg)], dtype=torch.float32, device=dev)

    torch.manual_seed(101)
    model = SGAT_CLMDA(nd, nm, nd + nm, **kw).to(dev)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)

    # Warmup 10 steps
    for _ in range(10):
        model.train()
        opt.zero_grad()
        sc, zd, zm, zdA, zmA, zdB, zmB = model(X, ei, SDt, SMt, ei_d, ei_m, ew_h=ew_h, ew_d=ew_d, ew_m=ew_m)
        l, _, _ = total_loss(sc[td, tm], ty, zdA, zdB, zmA, zmB, lam_cl=0.05, tau_cl=0.1)
        l.backward()
        opt.step()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
    proc = psutil.Process()

    t0 = time.perf_counter()
    for _ in range(40):
        model.train()
        opt.zero_grad()
        sc, zd, zm, zdA, zmA, zdB, zmB = model(X, ei, SDt, SMt, ei_d, ei_m, ew_h=ew_h, ew_d=ew_d, ew_m=ew_m)
        l, _, _ = total_loss(sc[td, tm], ty, zdA, zdB, zmA, zmB, lam_cl=0.05, tau_cl=0.1)
        l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_ep = ((time.perf_counter() - t0) / 40.0) * 1000.0
    rss_mb = proc.memory_info().rss / (1024 ** 2)
    vram_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0

    # Measure gate distribution (<0.5 and <0.3) for DEG variants
    model.eval()
    with torch.no_grad():
        _ = model(X, ei, SDt, SMt, ei_d, ei_m, ew_h=ew_h, ew_d=ew_d, ew_m=ew_m)
        sp_05 = model.get_edge_sparsity(0.5)
        sp_03 = model.get_edge_sparsity(0.3)

    return {
        "model": name,
        "device": dev.type,
        "params": params,
        "ms_per_epoch": round(ms_ep, 2),
        "rss_mb": round(rss_mb, 1),
        "vram_mb": round(vram_mb, 1),
        "sparsity_lt_0.5": round(sp_05, 2),
        "sparsity_lt_0.3": round(sp_03, 2),
    }


def main():
    ds = DatasetLoader(Config().data_path, 42)
    sp = ds.get_kfold_splits(5, shuffle_seed=101)[0]
    configs = [
        ("NGAT-CLMDA (Full 3L)", dict(n_layers=3, dropout=0.3, edge_gating_mode="node_norm", architecture="parallel", encoder_type="full", decoder_type="bilinear", init_tau=0.3)),
        ("Parallel + DEG (learnable)", dict(n_layers=3, dropout=0.3, edge_gating_mode="differentiable_edge", architecture="parallel", encoder_type="full", decoder_type="bilinear", init_tau=0.1, freeze_tau=False)),
        ("Parallel + DEG (fixed 0.3)", dict(n_layers=3, dropout=0.3, edge_gating_mode="differentiable_edge", architecture="parallel", encoder_type="full", decoder_type="bilinear", init_tau=0.3, freeze_tau=True)),
        ("Parallel + DEG (hard 0.3)", dict(n_layers=3, dropout=0.3, edge_gating_mode="differentiable_edge_hard", architecture="parallel", encoder_type="full", decoder_type="bilinear", init_tau=0.3, freeze_tau=True, hard_threshold=0.3)),
        ("Serial (GCATCMDA-style)", dict(n_layers=3, dropout=0.3, edge_gating_mode="node_norm", architecture="serial", encoder_type="full", decoder_type="bilinear")),
        ("GCN (single-branch)", dict(n_layers=3, dropout=0.3, edge_gating_mode="node_norm", architecture="parallel", encoder_type="gcn_only", decoder_type="bilinear")),
        ("GAT (single-branch)", dict(n_layers=3, dropout=0.3, edge_gating_mode="node_norm", architecture="parallel", encoder_type="gat_only", decoder_type="bilinear")),
    ]
    out = {}
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        for name, kw in configs:
            r = bench_config(name, kw, dev, ds, sp)
            out[f"{name}|{dev.type}"] = r
            print(f"{name:28s} | {dev.type:4s} | params={r['params']:,} | {r['ms_per_epoch']:6.2f} ms/ep | RSS={r['rss_mb']} MB | VRAM={r['vram_mb']} MB", flush=True)
    json.dump(out, open("sgat_clmda_outputs/speed_memory_benchmark_v2.json", "w"), indent=2)


if __name__ == "__main__":
    main()
