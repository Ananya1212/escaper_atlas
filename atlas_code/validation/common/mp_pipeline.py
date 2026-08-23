#!/n/groups/patel/adithya/acenv/bin/python
"""Shared MP drug-shift analysis — IDENTICAL for SciPlex and Tahoe (comparability).

Emits the GRADED METRIC only; it does NOT impose a hit threshold (that reading is
post-hoc, see read_distribution()). Both datasets run this verbatim.

Input: normalized (CP10k->log1p) A549 AnnData, 24h, 67 MP scores in .obs, plus obs
columns for drug + dose + a control label (via cfg).

Per dataset it produces, for every drug x MP:
  - residual shift  (top dose mean - vehicle mean, after regressing out G1/S+G2/M)
  - Cohen's d       = residual shift / per-MP residual SD   (scale-invariant effect size)
  - significance    = |residual shift| / per-MP vehicle-bootstrap noise floor ("floors above noise")
plus the cell-cycle confound (overlap) map. No threshold is applied here.
"""
import anndata as ad, pandas as pd, numpy as np, scanpy as sc, os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

MP_CSV = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
CC_CSV = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM7_ESM.csv"
NBOOT = 300
CC_MPS = ['MP1 Cell Cycle - G2/M','MP2 Cell Cycle - G1/S','MP3 Cell Cylce HMG-rich','MP5 Cell cycle single-nucleus']


def run(cfg):
    rng = np.random.RandomState(0); sc.settings.verbosity = 0
    R = cfg['results_dir']; os.makedirs(R, exist_ok=True)
    mp = pd.read_csv(MP_CSV); mpcols = list(mp.columns)
    cc = pd.read_csv(CC_CSV)
    g1s = cc[(cc.Signature=='G1/S') & (cc.Consensus==1)]['Gene'].astype(str).tolist()
    g2m = cc[(cc.Signature=='G2/M') & (cc.Consensus==1)]['Gene'].astype(str).tolist()
    cc_union = set(g1s) | set(g2m)
    ov = pd.Series({c: len(set(g for g in mp[c].dropna().astype(str) if g and g!='nan') & cc_union) for c in mpcols})
    ov.sort_values(ascending=False).to_frame('genes_shared_with_cellcycle').to_csv(f"{R}/MP_cellcycle_overlap.csv")

    A = ad.read_h5ad(cfg['norm_h5ad'])
    for col, genes in [('G1S_consensus', g1s), ('G2M_consensus', g2m)]:
        sc.tl.score_genes(A, [g for g in genes if g in A.var_names], score_name=col, use_raw=False)
    for m in [m for m in mpcols if m not in A.obs.columns]:
        sc.tl.score_genes(A, [g for g in mp[m].dropna().astype(str) if g in A.var_names], score_name=m, use_raw=False)
    obs = A.obs

    MPmat = obs[mpcols].to_numpy(float)
    z = lambda v: (v - v.mean())/v.std()
    Xcc = np.column_stack([np.ones(A.n_obs), z(obs['G1S_consensus'].values), z(obs['G2M_consensus'].values)])
    beta, *_ = np.linalg.lstsq(Xcc, MPmat, rcond=None)
    resid = pd.DataFrame(MPmat - Xcc @ beta, index=obs.index, columns=mpcols)

    veh = obs[cfg['drug_col']].astype(str) == cfg['control_value']
    dose = pd.to_numeric(obs[cfg['dose_col']], errors='coerce')
    treated = (dose == cfg['top_dose']) & (obs[cfg['drug_col']].astype(str) != cfg['control_value'])

    def shifts(mat):
        vm = mat.loc[veh.values].mean(); rows, nc = {}, {}
        for drug, idx in obs.loc[treated].groupby(cfg['drug_col'], observed=True).groups.items():
            if len(idx) >= cfg['min_cells']:
                rows[drug] = mat.loc[idx].mean() - vm; nc[drug] = len(idx)
        return pd.DataFrame(rows).T[mpcols], pd.Series(nc)
    raw_shift, ncells = shifts(pd.DataFrame(MPmat, index=obs.index, columns=mpcols))
    res_shift, _      = shifts(resid)
    n_med = int(np.median(ncells))

    def floor(mat):                                            # per-MP disjoint-reference vehicle bootstrap
        v = mat.iloc[np.where(veh.values)[0]].to_numpy(); nv = len(v); out = np.empty((NBOOT, len(mpcols)))
        for b in range(NBOOT):
            pick = rng.choice(nv, n_med, replace=False); m = np.ones(nv, bool); m[pick] = False
            out[b] = v[pick].mean(0) - v[m].mean(0)
        return np.percentile(np.abs(out), 99, axis=0)
    thr_res = floor(resid)
    sd_res = resid.std(axis=0).to_numpy()

    cohen_d = res_shift / sd_res                               # scale-invariant effect size
    floors_above = res_shift.abs() / thr_res                  # significance: how many noise floors

    # ---- save graded metric (NO threshold) ----
    res_shift.to_csv(f"{R}/drugMP_residual_shift.csv")
    cohen_d.to_csv(f"{R}/drugMP_cohend.csv")
    floors_above.to_csv(f"{R}/drugMP_floors_above_noise.csv")
    pd.DataFrame({'MP':mpcols,'noise_floor_residual':thr_res,'sd_residual':sd_res,
                  'cellcycle_overlap':ov[mpcols].values}).to_csv(f"{R}/MP_floors_sd.csv", index=False)
    long = pd.DataFrame({'drug':np.repeat(res_shift.index, len(mpcols)),
                         'MP':np.tile(mpcols, res_shift.shape[0]),
                         'residual_shift':res_shift.to_numpy().ravel(),
                         'cohen_d':cohen_d.to_numpy().ravel(),
                         'floors_above':floors_above.to_numpy().ravel()})
    long['cellcycle_overlap'] = ov.reindex(long['MP']).values
    long.to_csv(f"{R}/drugMP_long_metric.csv", index=False)
    json.dump({'metric':'cohen_d (=residual shift / per-MP residual SD) + floors_above (=|shift|/noise floor)',
               'note':'NO hit threshold imposed; sparse-vs-graded is read post-hoc from the distribution',
               'nboot':NBOOT,'top_dose':cfg['top_dose'],'min_cells':cfg['min_cells']},
              open(f"{R}/metric_spec.json",'w'), indent=2)
    print(f"=== {cfg['name']} === cells={A.n_obs}, drugs={res_shift.shape[0]}, median drug n={n_med}, vehicle n={int(veh.sum())}")
    read_distribution(R, cfg, long, ov, cohen_d, floors_above, res_shift)
    return long


def read_distribution(R, cfg, long, ov, cohen_d, floors_above, res_shift):
    """POST-HOC: read the effect-size distribution + effect-size x significance scatter.
    Reports the shape (natural break => sparse; continuum => graded). Imposes no threshold."""
    ad_ = long['cohen_d'].abs().to_numpy()
    ad_ = ad_[np.isfinite(ad_)]
    print("\n[distribution of |Cohen d| over all drug x MP residuals]")
    for q in [50,75,90,95,99,99.9,100]:
        print(f"   p{q:>5}: {np.percentile(ad_, q):.3f}")
    for d in [0.2,0.5,0.8,1.0,1.5,2.0]:
        print(f"   frac |d|>={d}: {(ad_>=d).mean():.4f}  ({int((ad_>=d).sum())} of {ad_.size})")
    # crude natural-break probe: largest relative gap in the sorted upper tail
    s = np.sort(ad_); tail = s[s>np.percentile(ad_,80)]
    if len(tail) > 10:
        gaps = np.diff(tail); i = int(np.argmax(gaps))
        print(f"   largest gap in upper-tail |d|: {gaps[i]:.3f} at |d|~{tail[i]:.2f} (>break => candidate sparse cut)")

    fig, ax = plt.subplots(1,2, figsize=(13,5))
    ax[0].hist(long['cohen_d'].clip(-4,4), bins=120, color='steelblue'); ax[0].set_yscale('log')
    ax[0].set_xlabel("Cohen's d (residual, signed)"); ax[0].set_ylabel("drug x MP count (log)")
    ax[0].set_title(f"{cfg['name']}: residual effect-size distribution")
    cc_mask = long['MP'].isin(CC_MPS)
    ax[1].scatter(long.loc[~cc_mask,'cohen_d'].abs(), long.loc[~cc_mask,'floors_above'], s=6, alpha=.25, color='gray', label='other MPs')
    ax[1].scatter(long.loc[cc_mask,'cohen_d'].abs(), long.loc[cc_mask,'floors_above'], s=10, alpha=.5, color='orange', label='cell-cycle MPs')
    cd, cm = cfg.get('canary_drug'), cfg.get('canary_mp','MP28 NRF2 targets')
    if cd and cd in res_shift.index:
        ax[1].scatter([abs(cohen_d.loc[cd,cm])],[floors_above.loc[cd,cm]], s=80, color='red', marker='*', label=f'canary {cm}')
    ax[1].set_xlabel("|Cohen's d| (effect size)"); ax[1].set_ylabel("|shift| / noise floor (significance)")
    ax[1].set_yscale('log'); ax[1].axhline(1, ls='--', c='k', lw=.7); ax[1].legend(fontsize=8)
    ax[1].set_title("effect-size x significance")
    fig.tight_layout(); fig.savefig(f"{R}/effectsize_distribution.png", dpi=150); plt.close()
    print(f"\n[validation, descriptive — no gate]")
    print("   cell-cycle MPs median |d|:", round(float(cohen_d.loc[:,CC_MPS].abs().median().median()),3),
          "| non-cc MPs median |d|:", round(float(cohen_d.drop(columns=CC_MPS).abs().median().median()),3))
    if cd and cd in res_shift.index:
        print(f"   canary {cd}->{cm}: |d|={abs(cohen_d.loc[cd,cm]):.2f}, floors_above={floors_above.loc[cd,cm]:.1f}")
    print("saved -> effectsize_distribution.png")
