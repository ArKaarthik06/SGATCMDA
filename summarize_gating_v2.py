import json, numpy as np
from analyze_stats_v2 import compare_variants
d = json.load(open("sgat_clmda_outputs/ablation_v2_raw.json"))
vs = ["full", "tau_frozen_0.3", "deg_learnable", "deg_fixed_0.3", "deg_hard_0.3"]
rows = compare_variants(d, "full", vs, seeds=range(101, 106))
print(f"{'Variant':16s} | {'Clean AUC':17s} | {'Noisy (+15%)':17s} | {'ms/ep':6s} | {'Params':9s} | {'Sparsity':8s} | {'Perm p':7s}")
print("-" * 98)
for var, n, ma, sa, mp, sp_, diff, wp, pp, ci in rows:
    keys = [f"{var}|{s}|{f}" for s in range(101, 106) for f in range(5)]
    noisy = [d[k]["auc_noisy"] for k in keys if d[k]["auc_noisy"] is not None]
    ms = np.mean([d[k]["ms_per_epoch"] for k in keys])
    par = d[keys[0]]["params"]
    spar = np.mean([d[k]["edge_sparsity_pct"] for k in keys])
    pp_s = "—" if pp is None else f"{pp:.4f}"
    n_s = f"{np.mean(noisy):.4f} +/- {np.std(noisy):.4f}" if noisy else "n/a"
    print(f"{var:16s} | {ma:.4f} +/- {sa:.4f} | {n_s:17s} | {ms:6.1f} | {par:9d} | {spar:7.1f}% | {pp_s:7s}")
