"""Analyze degree-popularity bias vs biological signal beyond degree in the Disbiome plausibility check (R1-5)."""
import json, re, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader

ds = DatasetLoader(Config().data_path, 42)
npz = np.load("sgat_clmda_outputs/final_case_scores.npz", allow_pickle=True)
mean_scores = npz["mean"]        # shape (39, 292)
micro_mean = npz["micro_mean"]   # mean predicted score over unrecorded pairs per microbe
deg = npz["deg"]                 # training HMDAD degree per microbe

# Correlation between microbe HMDAD degree and global mean unrecorded score
r_s, p_s = spearmanr(deg, micro_mean)
r_p, p_p = pearsonr(deg, micro_mean)
print(f"Global microbe degree vs mean predicted unrecorded score (N={ds.nm} microbes):")
print(f"  Spearman rho = {r_s:.4f} (p = {p_s:.2e}), Pearson r = {r_p:.4f} (p = {p_p:.2e})")

# Load Disbiome dump to evaluate hit rate for low-degree vs high-degree unrecorded pairs
DIS = json.load(open("external_data/disbiome/disbiome_experiments.json", encoding="utf-8"))
MAP = {
    "Asthma": ["asthma"],
    "COPD": ["chronic obstructive pulmonary", "copd"],
    "Type 2 diabetes": ["type 2 diabetes"],
    "Obesity": ["obesity"],
    "Inflammatory bowel disease(IBD)": ["inflammatory bowel", "crohn", "ulcerative colitis"]
}
def genus(n):
    return re.sub(r"[^a-z ]", "", n.lower()).split()[0] if n.strip() else ""

disb = {d: {genus(x["organism_name"]) for x in DIS if any(k in x["disease_name"].lower() for k in ks) and x["organism_name"]} for d, ks in MAP.items()}

# Across the 5 diseases, stratify unrecorded candidates by HMDAD microbe degree (deg == 1 vs deg >= 2)
# and compare Top-K model precision vs base rate within the same degree stratum!
print("\n=== STRATIFIED DISBIOME PLAUSIBILITY CHECK (HOLDING DEGREE CONSTANT) ===")
df_cs = pd.read_csv("sgat_clmda_outputs/case_studies_disbiome_final.csv")
print("Case-study top-50 mean microbe degree:", df_cs["MicrobeKnownDiseases"].mean())
print("Case-study top-50 Disbiome hit rate:", df_cs["Disbiome_Genus_Match"].sum(), "/ 50 =", f"{df_cs['Disbiome_Genus_Match'].mean()*100:.1f}%")

for deg_group, mask_fn in [("Degree == 1 (Singletons)", lambda d: d == 1), ("Degree >= 2 (Multi-disease)", lambda d: d >= 2)]:
    hits_top, total_top = 0, 0
    hits_pool, total_pool = 0, 0
    for d_name in MAP:
        di = ds.d2i[d_name]
        cand = np.where((ds.A[di] == 0) & mask_fn(deg))[0]
        top10_in_stratum = cand[np.argsort(-mean_scores[di, cand])][:10]
        val_top = [genus(ds.i2m[m]) in disb[d_name] for m in top10_in_stratum]
        val_pool = [genus(ds.i2m[m]) in disb[d_name] for m in cand]
        hits_top += sum(val_top); total_top += len(val_top)
        hits_pool += sum(val_pool); total_pool += len(val_pool)
    print(f"Stratum [{deg_group}]: Model Top-10/disease = {hits_top}/{total_top} ({hits_top/total_top*100:.1f}%) vs Stratum Base Rate = {hits_pool/total_pool*100:.1f}%")
