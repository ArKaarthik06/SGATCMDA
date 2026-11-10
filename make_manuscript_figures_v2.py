"""Figures 1-8 of manuscript v2 (final SGAT-CLMDA). All values are read from the result files; run after the experiments have finished."""
import glob, json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = 'sgat_clmda_outputs/'; L = lambda f: json.load(open(O + f))
S10 = list(range(101, 111)); K10 = [f'{s}|{k}' for s in S10 for k in range(5)]; K5 = K10[:25]
fin = {}
for f in glob.glob(O + 'pure_neural_verify_f*.json'): fin.update(json.load(open(f)))
def var(v, keys, tags=('f',)):
    d = {}
    for t in tags: d.update(L(f'final_{v}_{t}.json'))
    return np.array([d[k] for k in keys])
PF = {'SGAT-CLMDA': np.array([fin[k] for k in K10]), 'GCN': var('gcn_only', K10, 'fgh'), 'GAT': var('gat_only', K10, 'fgh'), 'GCATCMDA-style': var('serial', K10, 'fgh')}
OR = {'SGAT-CLMDA': var('leaky', K5), 'GCN': var('leaky_gcn_only', K5), 'GAT': var('leaky_gat_only', K5), 'GCATCMDA-style': var('leaky_serial', K5)}
C = {'orig': '#c8553d', 'fold': '#2a6f97', 'grey': '#6c757d', 'hit': '#2a9d8f'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

# Fig. 1 per-seed AUC
fig, ax = plt.subplots(figsize=(6.2, 3.2)); x = np.arange(10)
pf = [PF['SGAT-CLMDA'][i * 5:(i + 1) * 5, 0].mean() for i in range(10)]; org = [OR['SGAT-CLMDA'][i * 5:(i + 1) * 5, 0].mean() for i in range(5)]
ax.plot(x, pf, 's-', c=C['fold'], label=f'Per-fold recomputation (10 seeds), mean {np.mean(pf):.3f}'); ax.plot(x[:5], org, 'o-', c=C['orig'], label=f'Full-matrix similarities (seeds 101-105), mean {np.mean(org):.3f}')
ax.set_xticks(x); ax.set_xticklabels(S10); ax.set_xlabel('Random seed'); ax.set_ylabel('AUC (mean of five folds)'); ax.set_ylim(0.87, 0.98); ax.legend(frameon=False, fontsize=8, loc='center right')
plt.tight_layout(); plt.savefig('figures/v2_fig1_per_seed.png', dpi=200); plt.close()

# Fig. 2 (a) AUC, (b) AUPR
names = list(PF); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2)); xs = np.arange(len(names)); w = 0.38
for ax, idx, lab in zip(axs, (0, 1), ('AUC', 'AUPR')):
    ax.bar(xs - w / 2, [OR[n][:, idx].mean() for n in names], w, yerr=[OR[n][:, idx].std() for n in names], capsize=2, color=C['orig'], label='Full-matrix similarities (5 seeds)')
    ax.bar(xs + w / 2, [PF[n][:, idx].mean() for n in names], w, yerr=[PF[n][:, idx].std() for n in names], capsize=2, color=C['fold'], label='Per-fold recomputation (10 seeds)')
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=25, ha='right'); ax.set_ylim(0.8, 1.0); ax.set_ylabel(lab); ax.set_title(f'({"ab"[idx]})', loc='left', fontsize=9)
axs[0].legend(frameon=False, fontsize=7, loc='upper right'); plt.tight_layout(); plt.savefig('figures/v2_fig2_models.png', dpi=200); plt.close()

# Fig. 4 ablation
abl = [('Full model', PF['SGAT-CLMDA'][:25]), ('Without contrastive learning', var('no_cl', K5)), ('Two encoder layers', var('two_layer', K5)), ('Dot-product decoder', var('dot', K5)),
       ('Serial GCN-to-GAT encoder', PF['GCATCMDA-style'][:25]), ('GCN-only encoder', PF['GCN'][:25]), ('GAT-only encoder', PF['GAT'][:25])]
fig, ax = plt.subplots(figsize=(6.2, 3.4)); y = np.arange(len(abl))[::-1]
ax.barh(y, [a[:, 0].mean() for _, a in abl], xerr=[a[:, 0].std() for _, a in abl], color=[C['fold']] + [C['grey']] * (len(abl) - 1), capsize=2); ax.axvline(abl[0][1][:, 0].mean(), ls=':', c=C['orig'])
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in abl]); ax.set_xlim(0.8, 0.95); ax.set_xlabel('AUC (mean ± SD, five folds × five seeds)'); plt.tight_layout(); plt.savefig('figures/v2_fig4_ablation.png', dpi=200); plt.close()

# Fig. 5 (a) trajectories, (b) final tau
D = L('final_diagnostics.json'); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for f, t in D['tau_traj'].items(): axs[0].plot(range(1, len(t) + 1), t, label=f'Fold {int(f) + 1}')
axs[0].axhline(0.1, ls=':', c=C['grey']); axs[0].set_xlabel('Training epoch'); axs[0].set_ylabel('Mean τ'); axs[0].legend(frameon=False, fontsize=7); axs[0].set_title('(a)', loc='left')
ft = [D['final_tau'][str(k)] for k in range(5)]; axs[1].bar(range(1, 6), ft, color=C['fold']); axs[1].axhline(0.1, ls=':', c=C['grey'], label='Initial τ = 0.1'); axs[1].set_xlabel('Fold'); axs[1].set_ylabel('Final τ'); axs[1].legend(frameon=False, fontsize=7); axs[1].set_title('(b)', loc='left')
for i, v in enumerate(ft): axs[1].text(i + 1, v + 0.002, f'{v:.3f}', ha='center', fontsize=7)
plt.tight_layout(); plt.savefig('figures/v2_fig5_tau.png', dpi=200); plt.close()

# Fig. 6 (a)-(e) top-10 predictions; Fig. 7 top-20 microbes
import pandas as pd
cs = pd.read_csv(O + 'case_studies_disbiome_final.csv'); dis = list(dict.fromkeys(cs.Disease)); fig, axs = plt.subplots(1, 5, figsize=(13, 3.2))
for k, (ax, d) in enumerate(zip(axs, dis)):
    s = cs[cs.Disease == d].sort_values('Rank'); cols = [C['hit'] if b else C['fold'] for b in s.Disbiome_Genus_Match]
    ax.barh(range(10)[::-1], s.MeanScore, color=cols); ax.set_yticks(range(10)[::-1]); ax.set_yticklabels(s.Microbe, fontsize=6.5); ax.set_xlim(0, 1); ax.set_xlabel('Mean predicted score', fontsize=7)
    ax.set_title(f'({"abcde"[k]}) {d.replace("Inflammatory bowel disease(IBD)", "IBD")}', fontsize=8, loc='left')
plt.tight_layout(); plt.savefig('figures/v2_fig6_top10.png', dpi=200); plt.close()
Z = np.load(O + 'final_case_scores.npz', allow_pickle=True); order = np.argsort(-Z['micro_mean'])[:20]
fig, ax = plt.subplots(figsize=(6.2, 5.0)); sc = ax.scatter(Z['micro_mean'][order][::-1], range(20), c=Z['deg'][order][::-1], cmap='YlOrRd', s=70, vmin=0)
for i, m in enumerate(order[::-1]): ax.plot([0.5, Z['micro_mean'][m]], [i, i], c='#cccccc', zorder=0)
ax.set_yticks(range(20)); ax.set_yticklabels([f'{20 - i}. {Z["names"][m]}' for i, m in enumerate(order[::-1])], fontsize=7.5); ax.set_xlabel('Mean predicted score over unrecorded pairs'); plt.colorbar(sc, label='Known associations in HMDAD')
plt.tight_layout(); plt.savefig('figures/v2_fig7_top20.png', dpi=200); plt.close()

# Fig. 8 (a) distributions, (b) box plots of held-out scores
pos, neg = np.array(D['test_pos']), np.array(D['test_neg']); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
bins = np.linspace(0, 1, 26); axs[0].hist(neg, bins, alpha=0.7, color=C['fold'], label=f'Unrecorded (n={len(neg)})', density=True); axs[0].hist(pos, bins, alpha=0.7, color=C['orig'], label=f'Held-out associations (n={len(pos)})', density=True)
axs[0].set_xlabel('Predicted score'); axs[0].set_ylabel('Density'); axs[0].legend(frameon=False, fontsize=7); axs[0].set_title('(a)', loc='left')
axs[1].boxplot([neg, pos], labels=['Unrecorded', 'Held-out'], showfliers=True); axs[1].set_ylabel('Predicted score'); axs[1].set_title('(b)', loc='left')
plt.tight_layout(); plt.savefig('figures/v2_fig8_scores.png', dpi=200); plt.close()
print('figures done; held-out median score', round(float(np.median(pos)), 3), 'vs unrecorded', round(float(np.median(neg)), 3))
