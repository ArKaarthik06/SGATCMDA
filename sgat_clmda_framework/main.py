import os
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import argparse
import json
import torch
import numpy as np
import pandas as pd

from .config import Config
from .data.dataset_loader import DatasetLoader
from .data.similarity import SimilarityEngine
from .data.graph_builder import GraphBuilder
from .models.sgat_model import SGAT_CLMDA
from .training.trainer import Trainer
from .training.evaluator import Evaluator
from .analysis.leakage_audit import LeakageAuditor
from .analysis.cka_similarity import RepresentationSimilarityAuditor
from .analysis.ablation_suite import AblationSuite
from .analysis.graph_proximity import GraphProximityAuditor
from .analysis.case_study_engine import CaseStudyEngine
from .analysis.visualization import Visualizer

def run_cross_validation(config: Config, dataset: DatasetLoader, device: torch.device):
    print("\n" + "="*60)
    print("▶ 1. MAIN 5-FOLD CROSS-VALIDATION (STRICT HONEST PROTOCOL)")
    print("   Per-Fold Recalculated GIP + Cosine Similarities (Reviewer Comment 1)")
    print("="*60)

    splits = dataset.get_kfold_splits(k_folds=config.k_folds, shuffle_seed=config.seed)
    all_auc, all_aupr = [], []
    all_fpr, all_tpr = [], []
    all_prec, all_rec = [], []
    all_tau_hist = []

    best_model_state = None
    best_auc = 0.0

    for fold_idx, split in enumerate(splits):
        A_tr = split['A_tr']
        tr_pd, tr_pm = split['tr_pd'], split['tr_pm']
        te_pd, te_pm = split['te_pd'], split['te_pm']
        te_neg_d, te_neg_m = split['te_neg_d'], split['te_neg_m']

        # Recalculate SD and SM strictly on A_tr
        SD_fold, SM_fold = SimilarityEngine.compute_fold_similarities(A_tr)
        X_tr, ei_h = GraphBuilder.build_hetero_network(A_tr, SD_fold, SM_fold, config.sim_threshold)
        ei_d, ei_m = GraphBuilder.build_sim_networks(SD_fold, SM_fold, config.sim_threshold)

        FD = torch.tensor(SD_fold, dtype=torch.float32, device=device)
        FM = torch.tensor(SM_fold, dtype=torch.float32, device=device)
        X_tr = X_tr.to(device)
        ei_h = ei_h.to(device)
        ei_d = ei_d.to(device)
        ei_m = ei_m.to(device)

        rng = np.random.RandomState(config.seed + fold_idx)
        neg_sel = rng.choice(len(dataset.neg_d_all), size=len(tr_pd), replace=False)
        train_d = torch.tensor(np.concatenate([tr_pd, dataset.neg_d_all[neg_sel]]), dtype=torch.long, device=device)
        train_m = torch.tensor(np.concatenate([tr_pm, dataset.neg_m_all[neg_sel]]), dtype=torch.long, device=device)
        train_y = torch.tensor(np.concatenate([np.ones(len(tr_pd)), np.zeros(len(tr_pd))]), dtype=torch.float32, device=device)

        model = SGAT_CLMDA(
            dataset.nd, dataset.nm, feat_dim=dataset.nd + dataset.nm,
            hidden=config.hidden_dim, out_dim=config.out_dim,
            n_layers=config.n_layers, heads=config.heads, dropout=config.dropout,
            edge_gating_mode=config.edge_gating_mode, init_tau=config.init_tau
        ).to(device)

        trainer = Trainer(model, device, lr=config.learning_rate, weight_decay=config.weight_decay,
                          patience=config.patience, max_epochs=config.epochs,
                          lam_cl=config.cl_weight, tau_cl=config.cl_temperature, cl_mode=config.cl_mode)
        
        train_res = trainer.fit(X_tr, ei_h, FD, FM, ei_d, ei_m, train_d, train_m, train_y, verbose=False)
        all_tau_hist.append(train_res['tau_history'])

        eval_res = Evaluator.evaluate_model(model, X_tr, ei_h, FD, FM, ei_d, ei_m, te_pd, te_pm, te_neg_d, te_neg_m)
        all_auc.append(eval_res['auc'])
        all_aupr.append(eval_res['aupr'])
        all_fpr.append(eval_res['fpr'])
        all_tpr.append(eval_res['tpr'])
        all_prec.append(eval_res['precision'])
        all_rec.append(eval_res['recall'])

        print(f"  Fold {fold_idx+1}/{config.k_folds} -> AUC: {eval_res['auc']:.4f} | AUPR: {eval_res['aupr']:.4f}")

        if eval_res['auc'] > best_auc:
            best_auc = eval_res['auc']
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    mean_auc, std_auc = np.mean(all_auc), np.std(all_auc)
    mean_aupr, std_aupr = np.mean(all_aupr), np.std(all_aupr)
    print("-"*60)
    print(f"  5-Fold CV Mean AUC  : {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"  5-Fold CV Mean AUPR : {mean_aupr:.4f} ± {std_aupr:.4f}")
    print("="*60)

    # Save visualization
    vis = Visualizer(config.output_dir)
    vis.plot_roc(all_fpr, all_tpr, all_auc)
    vis.plot_pr(all_prec, all_rec, all_aupr)

    return {
        'all_auc': all_auc, 'all_aupr': all_aupr,
        'mean_auc': float(mean_auc), 'std_auc': float(std_auc),
        'mean_aupr': float(mean_aupr), 'std_aupr': float(std_aupr),
        'best_model_state': best_model_state
    }

def run_all(config: Config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using compute device: {device}")
    dataset = DatasetLoader(config.data_path, seed=config.seed)
    print(f"Loaded HMDAD: {dataset.summary()}")

    # 1. Main Honest CV
    cv_res = run_cross_validation(config, dataset, device)

    # 2. Leakage Audit (Reviewer Comments 1 & 2)
    print("\n" + "="*60)
    print("▶ 2. LEAKAGE AUDIT & NON-LEARNING HEURISTICS (Reviewer Comments 1 & 2)")
    print("="*60)
    auditor = LeakageAuditor(dataset, device)
    non_learn_res = auditor.audit_non_learning_heuristics(k_folds=5)
    print("\n(A) Non-Learning Heuristics Evaluation (Comment 2):")
    for k, v in non_learn_res.items():
        print(f"  {k:<28}: AUC = {v['auc_mean']:.4f} ± {v['auc_std']:.4f} | AUPR = {v['aupr_mean']:.4f}")

    full_vs_recalc_res = auditor.compare_full_vs_recalculated_features(k_folds=5, epochs=120)
    print("\n(B) Feature Recalculation Ablation (Comment 1):")
    print(f"  Full Features (Leaky)  : AUC = {full_vs_recalc_res['Full Similarity Features (Leaky)']['auc_mean']:.4f}")
    print(f"  Recalculated (Honest)  : AUC = {full_vs_recalc_res['Recalculated Fold Features (Honest)']['auc_mean']:.4f}")
    print(f"  Feature Leakage Gap    : +{full_vs_recalc_res['leakage_gap_auc']:.4f} AUC units")

    vis = Visualizer(config.output_dir)
    vis.plot_leakage_audit(non_learn_res, full_vs_recalc_res)

    # 3. CKA & Branch Similarity (Reviewer Comment 4)
    print("\n" + "="*60)
    print("▶ 3. REPRESENTATION SIMILARITY (CKA & COSINE) (Reviewer Comment 4)")
    print("="*60)
    # Train full model to extract representations
    A_full = dataset.A
    SD_full, SM_full = SimilarityEngine.compute_fold_similarities(A_full)
    X_f, ei_f = GraphBuilder.build_hetero_network(A_full, SD_full, SM_full)
    ei_d_f, ei_m_f = GraphBuilder.build_sim_networks(SD_full, SM_full)
    FD_f = torch.tensor(SD_full, dtype=torch.float32, device=device)
    FM_f = torch.tensor(SM_full, dtype=torch.float32, device=device)
    X_f, ei_f = X_f.to(device), ei_f.to(device)
    ei_d_f, ei_m_f = ei_d_f.to(device), ei_m_f.to(device)

    model_final = SGAT_CLMDA(dataset.nd, dataset.nm, feat_dim=dataset.nd + dataset.nm).to(device)
    if cv_res['best_model_state']:
        model_final.load_state_dict(cv_res['best_model_state'], strict=False)

    cka_res = RepresentationSimilarityAuditor.audit_model_branches(model_final, X_f, ei_f)
    for l_name, m_dict in cka_res.items():
        print(f"  {l_name}: Linear CKA = {m_dict['linear_cka']:.4f} | Cosine = {m_dict['mean_cosine']:.4f} -> {m_dict['interpretation']}")

    # 4. Serial vs Parallel Architecture Across Seeds (Reviewer Comment 4)
    print("\n" + "="*60)
    print("▶ 4. SERIAL VS. PARALLEL HEAD-TO-HEAD ACROSS MULTIPLE SEEDS (Reviewer Comment 4)")
    print("="*60)
    abl_suite = AblationSuite(dataset, device)
    ser_par_res = abl_suite.compare_serial_vs_parallel(seeds=[42, 123, 456, 789, 2024], epochs=120)
    for arch, m in ser_par_res.items():
        if isinstance(m, dict) and 'auc_mean' in m:
            print(f"  {arch:<26}: Mean AUC = {m['auc_mean']:.4f} ± {m['auc_std']:.4f} | AUPR = {m['aupr_mean']:.4f}")
    print(f"  Advantage of Parallel Architecture: {ser_par_res['delta_auc']:+.4f} AUC")
    vis.plot_cka_and_branches(cka_res, ser_par_res)

    # 5. Contrastive Learning Ablation & Temperature Scan (Reviewer Comment 5)
    print("\n" + "="*60)
    print("▶ 5. CONTRASTIVE LEARNING ABLATION & TEMPERATURE SCAN (Reviewer Comment 5)")
    print("="*60)
    cl_res = abl_suite.contrastive_learning_ablation(epochs=120)
    print("  Independent CL Component Contributions:")
    for m, vals in cl_res.items():
        print(f"    Mode {m:<15}: AUC = {vals['auc_mean']:.4f}")

    temp_res = abl_suite.temperature_scan(temps=[0.1, 0.2, 0.5, 0.8, 1.0], epochs=100)
    print("  Temperature tau_CL Hyperparameter Scan:")
    for k, v in temp_res.items():
        print(f"    tau = {v['tau']:<4}: AUC = {v['auc']:.4f}")
    vis.plot_cl_ablation_and_temp(cl_res, temp_res)

    # 6. Case Studies, Stability, Proximity & Blind Validation (Reviewer Comment 6)
    print("\n" + "="*60)
    print("▶ 6. CASE STUDIES, STABILITY & BLIND VALIDATION (Reviewer Comment 6)")
    print("="*60)
    cs_engine = CaseStudyEngine(dataset, device)
    mean_sc, std_sc = cs_engine.evaluate_multi_seed_predictions(seeds=[42, 123, 456], epochs=120)

    case_diseases = ['Asthma', 'COPD', 'Type 2 diabetes', 'Obesity', 'Inflammatory bowel disease(IBD)']
    case_dfs = {}
    proximity_auditor = GraphProximityAuditor(dataset)

    for d in case_diseases:
        df_pred = cs_engine.get_novel_predictions_with_validation(mean_sc, std_sc, d, k=10)
        case_dfs[d] = df_pred
        confirmed_count = (df_pred['External Validation'] == 'Yes').sum()
        conf_rate = (confirmed_count / len(df_pred)) * 100.0
        print(f"\n  Top-10 for '{d}' (External Confirmation Rate: {conf_rate:.1f}%):")
        print(df_pred[['Rank', 'Microbe', 'Mean Score', 'Score Std', 'Pool Percentile (%)', 'External Validation']].to_string(index=False))

    vis.plot_case_studies(case_dfs)

    # Save final model and summary results
    torch.save(model_final.state_dict(), os.path.join(config.output_dir, "sgat_clmda_final.pt"))

    summary_json = {
        '5_fold_honest_cv': {
            'auc_mean': cv_res['mean_auc'], 'auc_std': cv_res['std_auc'],
            'aupr_mean': cv_res['mean_aupr'], 'aupr_std': cv_res['std_aupr']
        },
        'leakage_audit': {
            'non_learning_heuristics': non_learn_res,
            'full_vs_recalculated': full_vs_recalc_res
        },
        'branch_similarity_cka': cka_res,
        'serial_vs_parallel': ser_par_res,
        'contrastive_learning_ablation': cl_res,
        'temperature_scan': temp_res
    }
    with open(os.path.join(config.output_dir, "experiment_summary.json"), 'w') as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "="*60)
    print("✅ ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"   Outputs, metrics, and plots saved to: {config.output_dir}")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="SGAT-CLMDA Framework Runner")
    parser.add_argument('--run-all', action='store_true', help="Run complete experiment suite addressing all reviewer comments")
    parser.add_argument('--cv', action='store_true', help="Run 5-Fold Cross-Validation only")
    parser.add_argument('--serve', action='store_true', help="Start REST Microservice API server")
    parser.add_argument('--port', type=int, default=8000, help="Port for REST server")
    args = parser.parse_args()

    config = Config()

    if args.serve:
        from .service.api import start_server
        start_server(port=args.port)
    elif args.cv:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dataset = DatasetLoader(config.data_path)
        run_cross_validation(config, dataset, device)
    else:
        run_all(config)

if __name__ == '__main__':
    main()
