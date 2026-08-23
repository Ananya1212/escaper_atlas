#!/n/groups/patel/adithya/acenv/bin/python
"""SciPlex A549 pilot — Step 7: cell-cycle (G1/S + G2/M) regression on MP shifts.
1) Overlap of consensus (G1/S u G2/M) with each of 67 MPs  -> confounded-by-construction map.
2) Score consensus G1/S & G2/M per cell (MOESM7); regress them out of every MP per cell.
3) Residual drug x MP shifts (top dose vs vehicle), all 67 MPs.
4) Validation: (a) cell-cycle MPs go flat, (b) Dacinostat->NRF2 survives (canary),
   (c) sparse or still dense (vehicle-bootstrap noise floor, applied to raw AND residual).
Outputs -> results/A549/sciplex/.  proliferation_index NOT in this object
(came from the deleted HVG file); G1/S+G2/M are the proliferation regressors instead.
"""
import anndata as ad, pandas as pd, numpy as np, scanpy as sc, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
np_rng = np.random.RandomState(0)
sc.settings.verbosity = 0

NORM    = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/sciplex3/A549/adata_A549_normalized.h5ad"
MP_CSV  = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
CC_CSV  = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM7_ESM.csv"
RESULTS = "/n/scratch/users/a/adm808/cancer_atlas/results/A549/sciplex"
TOPDOSE = 10000.0; MIN_CELLS = 30; NBOOT = 300
CANARY_DRUG = 'Dacinostat (LAQ824)'; CANARY_MP = 'MP28 NRF2 targets'
CC_MPS = ['MP1 Cell Cycle - G2/M','MP2 Cell Cycle - G1/S','MP3 Cell Cylce HMG-rich','MP5 Cell cycle single-nucleus']
os.makedirs(RESULTS, exist_ok=True)

# ---- consensus cell-cycle sets ----
cc = pd.read_csv(CC_CSV)
g1s = cc[(cc.Signature=='G1/S') & (cc.Consensus==1)]['Gene'].astype(str).tolist()
g2m = cc[(cc.Signature=='G2/M') & (cc.Consensus==1)]['Gene'].astype(str).tolist()
cc_union = set(g1s) | set(g2m)
print(f"consensus G1/S={len(g1s)}, G2/M={len(g2m)}, union={len(cc_union)}")

# ---- [1] overlap of (G1/S u G2/M) with each MP (definitional, on MOESM4 top-50 lists) ----
mp = pd.read_csv(MP_CSV); mpcols = list(mp.columns)
ov = {}
for c in mpcols:
    sig = set(g for g in mp[c].dropna().astype(str) if g and g!='nan')
    ov[c] = len(sig & cc_union)
ov = pd.Series(ov).sort_values(ascending=False)
ov.to_frame('genes_shared_with_cellcycle').to_csv(f"{RESULTS}/MP_cellcycle_overlap.csv")
print("\n[1] MP overlap with consensus cell-cycle (top, =confounded-by-construction):")
print(ov[ov>0].to_string())
print(f"... {int((ov==0).sum())}/67 MPs have ZERO cell-cycle overlap (regression can speak to these cleanly)")

# ---- load object, score consensus G1/S & G2/M ----
A = ad.read_h5ad(NORM)
g1s_in = [g for g in g1s if g in A.var_names]; g2m_in = [g for g in g2m if g in A.var_names]
sc.tl.score_genes(A, g1s_in, score_name='G1S_consensus', use_raw=False)
sc.tl.score_genes(A, g2m_in, score_name='G2M_consensus', use_raw=False)
print(f"\nscored G1/S ({len(g1s_in)} genes), G2/M ({len(g2m_in)}) on {A.n_obs} cells")

obs = A.obs
MPmat = obs[mpcols].to_numpy(float)                               # cells x 67
z = lambda v: (v - v.mean())/v.std()
Xcc = np.column_stack([np.ones(A.n_obs), z(obs['G1S_consensus'].values), z(obs['G2M_consensus'].values)])
beta, *_ = np.linalg.lstsq(Xcc, MPmat, rcond=None)               # 3 x 67
RESID = MPmat - Xcc @ beta                                       # cells x 67  (cell-cycle removed)
resid = pd.DataFrame(RESID, index=obs.index, columns=mpcols)

veh = obs['vehicle'].astype(str)=='True'
dose = pd.to_numeric(obs['dose'], errors='coerce')
top = obs.index[(dose==TOPDOSE) & (obs['product_name'].astype(str)!='Vehicle')]
topdf = obs.loc[top]

def shifts(scoremat):
    vm = scoremat.loc[veh.values].mean()
    rows, ncell = {}, {}
    for drug, idx in topdf.groupby('product_name', observed=True).groups.items():
        if len(idx) >= MIN_CELLS:
            rows[drug] = scoremat.loc[idx].mean() - vm
            ncell[drug] = len(idx)
    return pd.DataFrame(rows).T[mpcols], pd.Series(ncell)

raw_shift, ncells = shifts(pd.DataFrame(MPmat, index=obs.index, columns=mpcols))
res_shift, _      = shifts(resid)
n_med = int(np.median(ncells)); n_veh = int(veh.sum())
print(f"\nactive drugs (top dose, >={MIN_CELLS}): {raw_shift.shape[0]} | median drug n={n_med}, vehicle n={n_veh}")

# ---- vehicle-bootstrap noise floor (per MP), separately for raw and residual ----
# pseudo-drug (size n_med) vs the DISJOINT rest of vehicle, mirroring real drug-vs-vehicle
# (avoids the self-overlap bias of comparing a subset to a mean that contains it).
def null_thresh(scoremat):
    vidx = np.where(veh.values)[0]
    vmat = scoremat.iloc[vidx].to_numpy()
    nv = len(vidx)
    nullshift = np.empty((NBOOT, len(mpcols)))
    for b in range(NBOOT):
        pick = np_rng.choice(nv, n_med, replace=False)
        mask = np.ones(nv, bool); mask[pick] = False
        nullshift[b] = vmat[pick].mean(0) - vmat[mask].mean(0)     # disjoint reference
    return np.percentile(np.abs(nullshift), 99, axis=0)            # per-MP 99% noise floor

thr_raw = null_thresh(pd.DataFrame(MPmat, index=obs.index, columns=mpcols))
thr_res = null_thresh(resid)
hit_raw = raw_shift.abs() > thr_raw
hit_res = res_shift.abs() > thr_res

def sparsity(hit, name):
    perdrug = hit.sum(axis=1)
    print(f"  [{name}] total hits={int(hit.values.sum())} | median MPs/drug={int(perdrug.median())} "
          f"| MPs hit by any drug={int(hit.any(axis=0).sum())}/67 | drugs w/ >=1 hit={int((perdrug>=1).sum())}/{hit.shape[0]}")
    return perdrug

print("\n[4c] sparsity BEFORE vs AFTER cell-cycle regression (same noise-floor method):")
sparsity(hit_raw, "raw   ")
sparsity(hit_res, "residual")

# ---- [4a] cell-cycle MPs flat? ----
print("\n[4a] cell-cycle MPs — #drugs hitting (raw -> residual), and median |shift|:")
for m in CC_MPS:
    print(f"   {m:<34} drugs hit {int(hit_raw[m].sum()):>3} -> {int(hit_res[m].sum()):>3} | "
          f"median|shift| {raw_shift[m].abs().median():.3f} -> {res_shift[m].abs().median():.3f}")

# ---- [4b] canary: Dacinostat -> NRF2 survives? ----
if CANARY_DRUG in raw_shift.index:
    r0 = raw_shift.loc[CANARY_DRUG, CANARY_MP]; r1 = res_shift.loc[CANARY_DRUG, CANARY_MP]
    print(f"\n[4b] CANARY {CANARY_DRUG} -> {CANARY_MP}: raw {r0:+.3f} -> residual {r1:+.3f} "
          f"| noise floor {thr_res[mpcols.index(CANARY_MP)]:.3f} | survives={abs(r1)>thr_res[mpcols.index(CANARY_MP)]} "
          f"| retained {100*r1/r0:.0f}%")

# ---- save + residual heatmap (display = expressed MPs not confounded) ----
res_shift.to_csv(f"{RESULTS}/drugMP_residual_shift_cellcycle_regressed.csv")
raw_shift.to_csv(f"{RESULTS}/drugMP_raw_shift_recompute.csv")
veh_mean = obs.loc[veh.values, mpcols].mean()
disp = [m for m in mpcols if veh_mean[m] > 0.10 and ov[m] <= 5]    # expressed AND low cc-overlap
Mh = res_shift[disp].loc[hit_res[disp].any(axis=1)]
if Mh.shape[0] >= 2:
    cg = sns.clustermap(Mh, cmap='RdBu_r', center=0,
                        vmin=-np.nanpercentile(np.abs(Mh.values),98), vmax=np.nanpercentile(np.abs(Mh.values),98),
                        figsize=(max(8,.4*Mh.shape[1]+4), max(6,.22*Mh.shape[0]+2)),
                        xticklabels=True, yticklabels=(Mh.shape[0]<=70),
                        cbar_kws={'label':'cell-cycle-residual shift'})
    cg.savefig(f"{RESULTS}/heatmap_residual_cellcycle_regressed.png", dpi=150); plt.close()
print("\nsaved -> ", RESULTS); print("DONE_STEP7")
