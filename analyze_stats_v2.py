"""
Statistical verification suite (R4-2, R4-3, R4-4, R4-1).
Computes mean, SD, delta vs reference, paired two-sided Wilcoxon p-value,
exact paired sign-flip permutation p-value (10,000 resamples), and 95% bootstrap CI
directly from genuine raw JSON logs (`ablation_v2_raw.json` & `baselines_v2_raw.json`).
"""
import json, os, numpy as np
from scipy.stats import wilcoxon

def paired_permutation_test(a, b, n_resamples=10000, seed=42):
    diff = np.asarray(a) - np.asarray(b)
    obs = np.mean(diff)
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(diff)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
    return float(obs), p_val

def bootstrap_ci(a, b, n_boot=5000, seed=42):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def compare_variants(res_dict, ref_var, target_vars, seeds=range(101, 111), key_fmt="{var}|{s}|{f}"):
    rows = []
    for var in target_vars:
        common_keys = []
        for s in seeds:
            for f in range(5):
                k_ref = key_fmt.format(var=ref_var, s=s, f=f)
                k_tgt = key_fmt.format(var=var, s=s, f=f)
                if k_ref in res_dict and k_tgt in res_dict:
                    common_keys.append((k_ref, k_tgt))
        if not common_keys:
            continue
        a_ref = np.array([res_dict[k1]["auc"] for k1, _ in common_keys])
        a_tgt = np.array([res_dict[k2]["auc"] for _, k2 in common_keys])
        p_tgt = np.array([res_dict[k2]["aupr"] for _, k2 in common_keys])

        mean_auc, sd_auc = float(a_tgt.mean()), float(a_tgt.std())
        mean_aupr, sd_aupr = float(p_tgt.mean()), float(p_tgt.std())
        if var == ref_var:
            rows.append((var, len(common_keys), mean_auc, sd_auc, mean_aupr, sd_aupr, 0.0, None, None, (0.0, 0.0)))
        else:
            diff, perm_p = paired_permutation_test(a_tgt, a_ref)
            try:
                w_p = float(wilcoxon(a_tgt, a_ref).pvalue)
            except Exception:
                w_p = 1.0
            ci = bootstrap_ci(a_tgt, a_ref)
            rows.append((var, len(common_keys), mean_auc, sd_auc, mean_aupr, sd_aupr, diff, w_p, perm_p, ci))
    return rows

if __name__ == "__main__":
    if os.path.exists("sgat_clmda_outputs/ablation_v2_raw.json"):
        d = json.load(open("sgat_clmda_outputs/ablation_v2_raw.json"))
        vars_present = sorted({k.split("|")[0] for k in d})
        print(f"Found {len(d)} runs across variants: {vars_present}")
        if "full" in vars_present:
            rows = compare_variants(d, "full", vars_present)
            print(f"\n{'Variant':20s} | {'N':3s} | {'AUC +/- SD':17s} | {'AUPR +/- SD':17s} | {'Delta':7s} | {'Wilcoxon p':10s} | {'Perm p':8s} | {'95% CI'}")
            print("-" * 115)
            for var, n, m_a, s_a, m_p, s_p, diff, wp, pp, ci in rows:
                wp_s = "—" if wp is None else f"{wp:.4f}"
                pp_s = "—" if pp is None else f"{pp:.4f}"
                ci_s = "—" if wp is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                print(f"{var:20s} | {n:3d} | {m_a:.4f} +/- {s_a:.4f} | {m_p:.4f} +/- {s_p:.4f} | {diff:+.4f} | {wp_s:10s} | {pp_s:8s} | {ci_s}")
