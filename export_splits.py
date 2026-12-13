"""Export deterministic 5-fold cross-validation splits and sampled negatives for seeds 101-110."""
import os, json, numpy as np
from sgat_clmda_framework.config import Config
from sgat_clmda_framework.data.dataset_loader import DatasetLoader

os.makedirs("splits", exist_ok=True)
ds = DatasetLoader(Config().data_path, 42)
out = {
    "dataset": "HMDAD",
    "nd": ds.nd,
    "nm": ds.nm,
    "n_associations": int(len(ds.pos_d_all)),
    "diseases": ds.diseases,
    "microbes": ds.microbes,
    "seeds": {}
}

for seed in range(101, 111):
    seed_data = []
    for sp in ds.get_kfold_splits(5, shuffle_seed=seed):
        rng = np.random.RandomState(seed * 10 + sp['fold'])
        n_neg = len(sp['tr_pd']) * 2
        ns = rng.choice(len(ds.neg_d_all), n_neg, replace=False)
        seed_data.append({
            "fold": int(sp['fold']),
            "tr_pos_d": sp['tr_pd'].tolist(),
            "tr_pos_m": sp['tr_pm'].tolist(),
            "tr_neg_d": ds.neg_d_all[ns].tolist(),
            "tr_neg_m": ds.neg_m_all[ns].tolist(),
            "te_pos_d": sp['te_pd'].tolist(),
            "te_pos_m": sp['te_pm'].tolist(),
            "te_neg_d": sp['te_neg_d'].tolist(),
            "te_neg_m": sp['te_neg_m'].tolist(),
        })
    out["seeds"][str(seed)] = seed_data

out_path = "splits/hmdad_splits_seeds_101_110.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f)
print(f"Exported {len(out['seeds'])} seeds (50 folds) to {out_path}")
