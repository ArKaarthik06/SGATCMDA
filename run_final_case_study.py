"""Case study of the final model: trained on all 450 HMDAD associations (no held-out set, so full-matrix similarity is legitimate), five seeds; top-10 unrecorded microbes per
disease, compared with Disbiome (downloaded dump), a popularity ranking and random pairs. Outputs: case_studies_disbiome_final.csv, case_study_summary_final.json, final_case_scores.npz."""
import json, re, numpy as np, pandas as pd, torch
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader
from sgat_clmda_framework.data.similarity import SimilarityEngine as SE
from sgat_clmda_framework.analysis.graph_proximity import GraphProximityAuditor
from final_model import FinalSGAT, train_final, predict
torch.set_num_threads(2); cfg = Config(); ds = DatasetLoader(cfg.data_path, 42)
DIS = json.load(open('external_data/disbiome/disbiome_experiments.json', encoding='utf-8'))
MAP = {'Asthma': ['asthma'], 'COPD': ['chronic obstructive pulmonary', 'copd'], 'Type 2 diabetes': ['type 2 diabetes'], 'Obesity': ['obesity'],
       'Inflammatory bowel disease(IBD)': ['inflammatory bowel', 'crohn', 'ulcerative colitis']}
def genus(n): return re.sub(r'[^a-z ]', '', n.lower()).split()[0] if n.strip() else ''
disb = {d: {genus(x['organism_name']) for x in DIS if any(k in x['disease_name'].lower() for k in ks) and x['organism_name']} for d, ks in MAP.items()}
validated = lambda d, m: genus(ds.i2m[m]) in disb[d]
SD, SM = SE.compute_fold_similarities(ds.A); S = []
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for seed in [201, 202, 203, 204, 205]:
    torch.manual_seed(seed); rng = np.random.RandomState(seed); n_neg = len(ds.pos_d_all) * 2
    ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
    td = torch.tensor(np.r_[ds.pos_d_all, ds.neg_d_all[ns]]); tm = torch.tensor(np.r_[ds.pos_m_all, ds.neg_m_all[ns]]); ty = torch.tensor(np.r_[np.ones(len(ds.pos_d_all)), np.zeros(n_neg)], dtype=torch.float32)
    model = FinalSGAT(ds.nd, ds.nm, ds.nd + ds.nm).to(dev); train_final(model, ds.A, td, tm, ty, rng); S.append(predict(model, ds.A, SD, SM)); print('seed', seed, 'done', flush=True)
S = np.stack(S); mean, std = S.mean(0), S.std(0); prox = GraphProximityAuditor(ds); deg = ds.A.sum(0); rows, summ = [], {}
for d in MAP:
    di = ds.d2i[d]; cand = np.where(ds.A[di] == 0)[0]; top = cand[np.argsort(-mean[di, cand])][:10]
    jac = [len(set(np.argsort(-np.where(ds.A[di] == 0, S[s, di], -1))[:10]) & set(top)) / 10 for s in range(5)]
    pop = cand[np.argsort(-deg[cand])][:10]; rnd = np.random.RandomState(0).choice(cand, 10, replace=False)
    for r, m in enumerate(top, 1):
        p = prox.analyze_pair_proximity(di, m)
        rows.append(dict(Disease=d, Rank=r, Microbe=ds.i2m[m], MeanScore=float(mean[di, m]), SeedStd=float(std[di, m]), ShortestPath=p['shortest_path_length'],
                         MicrobeKnownDiseases=p['target_microbe_known_diseases'], Disbiome_Genus_Match=bool(validated(d, m))))
    summ[d] = dict(disbiome_genera=len(disb[d]), top10_validated=int(sum(validated(d, m) for m in top)), popularity_top10_validated=int(sum(validated(d, m) for m in pop)),
                   random10_validated=int(sum(validated(d, m) for m in rnd)), pool_base_rate=float(np.mean([validated(d, m) for m in cand])), top10_seed_stability_jaccard_mean=float(np.mean(jac)),
                   top10_mean_microbe_degree=float(deg[top].mean()), pool_mean_microbe_degree=float(deg[cand].mean()))
pd.DataFrame(rows).to_csv('sgat_clmda_outputs/case_studies_disbiome_final.csv', index=False); json.dump(summ, open('sgat_clmda_outputs/case_study_summary_final.json', 'w'), indent=1)
unrec = ds.A == 0; micro_mean = np.array([mean[:, m][unrec[:, m]].mean() for m in range(ds.nm)])
np.savez('sgat_clmda_outputs/final_case_scores.npz', mean=mean, std=std, micro_mean=micro_mean, deg=deg, names=np.array([ds.i2m[m] for m in range(ds.nm)]))
print(json.dumps(summ, indent=1))
