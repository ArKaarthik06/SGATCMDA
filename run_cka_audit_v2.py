"""Compute Layer 1-3 Linear CKA and Mean Cosine similarity between parallel GCN and PreNorm-NGA branches (Table 4)."""
import json
import numpy as np
import torch
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.data.graph_builder import GraphBuilder
from sgat_clmda_framework.analysis.cka_similarity import RepresentationSimilarityAuditor
from final_model import FinalSGAT, train_final

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = DatasetLoader(Config().data_path, 42)
    seed = 101
    splits = ds.get_kfold_splits(5, shuffle_seed=seed)

    layer_ckas = {1: [], 2: [], 3: []}
    layer_coss = {1: [], 2: [], 3: []}
    fold0_res = None

    for sp in splits:
        A = sp["A_tr"]
        SDh, SMh = SE.compute_fold_similarities(A)
        rng = np.random.RandomState(seed * 10 + sp["fold"])
        n_neg = len(sp["tr_pd"]) * 2
        ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
        td = torch.tensor(np.r_[sp["tr_pd"], ds.neg_d_all[ns]])
        tm = torch.tensor(np.r_[sp["tr_pm"], ds.neg_m_all[ns]])
        ty = torch.tensor(np.r_[np.ones(len(sp["tr_pd"])), np.zeros(n_neg)], dtype=torch.float32)

        torch.manual_seed(seed * 100 + sp["fold"])
        model = FinalSGAT(ds.nd, ds.nm, ds.nd + ds.nm).to(dev)
        train_final(model, A, td, tm, ty, rng, record_tau=False)

        X_f, ei_f = GraphBuilder.build_hetero_network(A, SDh, SMh, 0.3)
        ei_d_f, ei_m_f = GraphBuilder.build_sim_networks(SDh, SMh, 0.3)
        ew_h, _, _ = GraphBuilder.build_edge_weights(ds.nd, ei_f, ei_d_f, ei_m_f, SDh, SMh, device=dev)
        X_f, ei_f = X_f.to(dev), ei_f.to(dev)

        model.eval()
        with torch.no_grad():
            reps = model.get_branch_representations(X_f, ei_f, ew_h=ew_h)

        cur = {}
        for li, (hg, ha) in enumerate(reps, 1):
            g_np, a_np = hg.cpu().numpy(), ha.cpu().numpy()
            cka = RepresentationSimilarityAuditor.linear_cka(g_np, a_np)
            cos = RepresentationSimilarityAuditor.mean_cosine_similarity(g_np, a_np)
            layer_ckas[li].append(cka)
            layer_coss[li].append(cos)
            cur[f"Layer_{li}"] = {"linear_cka": cka, "mean_cosine": cos}
        if sp["fold"] == 0:
            fold0_res = cur

    summary = {"seed": seed, "fold0": fold0_res, "5fold_mean": {}}
    print("Layer | 5-Fold Mean CKA (+/- SD) | 5-Fold Mean Cosine (+/- SD) | Fold-0 CKA / Cosine")
    for li in (1, 2, 3):
        mc, sc = float(np.mean(layer_ckas[li])), float(np.std(layer_ckas[li]))
        mcos, scos = float(np.mean(layer_coss[li])), float(np.std(layer_coss[li]))
        f0c = fold0_res[f"Layer_{li}"]["linear_cka"]
        f0s = fold0_res[f"Layer_{li}"]["mean_cosine"]
        summary["5fold_mean"][f"Layer_{li}"] = {
            "cka_mean": mc, "cka_std": sc, "cos_mean": mcos, "cos_std": scos
        }
        print(f"L{li}    | {mc:.4f} +/- {sc:.4f}         | {mcos:.4f} +/- {scos:.4f}            | {f0c:.4f} / {f0s:.4f}")
    with open("sgat_clmda_outputs/cka_audit_v2.json", "w") as fp:
        json.dump(summary, fp, indent=2)

if __name__ == "__main__":
    main()
