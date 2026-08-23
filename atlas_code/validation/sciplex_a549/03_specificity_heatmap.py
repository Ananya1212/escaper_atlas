#!/n/groups/patel/adithya/acenv/bin/python
"""SciPlex A549 pilot — Step 6: specificity-corrected (drug x MP) heatmap.
- raw shift = mean(drug, top dose) - mean(vehicle), per MP, vs A549 24h vehicle
- specificity correction: divide each drug's MP-shift vector by that drug's
  mean-ABS-shift across ALL 67 MPs  (down-weights global/cytotoxic responders)
- display on the "expressed" MPs (vehicle mean > 0.10) + forced cell-cycle MPs
Outputs -> results/A549/sciplex/. Looking for SPARSITY, not a wash.
"""
import anndata as ad, pandas as pd, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

NORM    = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/sciplex3/A549/adata_A549_normalized.h5ad"
MP_CSV  = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
RESULTS = "/n/scratch/users/a/adm808/cancer_atlas/results/A549/sciplex"
TOPDOSE = 10000.0
MIN_CELLS = 30
DENOM_FLOOR = 0.01          # drugs flatter than this everywhere -> inactive, excluded (noise guard)
HIT = 2.0                   # |corrected| > HIT = a specific hit
CELLCYCLE = ['MP1 Cell Cycle - G2/M','MP2 Cell Cycle - G1/S',
             'MP3 Cell Cylce HMG-rich','MP5 Cell cycle single-nucleus']
os.makedirs(RESULTS, exist_ok=True)

A = ad.read_h5ad(NORM)
mpcols = list(pd.read_csv(MP_CSV).columns)               # all 67
obs = A.obs
veh = obs['vehicle'].astype(str) == 'True'
veh_mean = obs.loc[veh, mpcols].mean()                   # 67-vector
print(f"vehicle cells (24h): {int(veh.sum())}")

# ---- raw shifts: drugs at top dose vs vehicle ----
dose = pd.to_numeric(obs['dose'], errors='coerce')
top = obs[(dose == TOPDOSE) & (obs['product_name'].astype(str) != 'Vehicle')]
rows = {}
ncells = {}
for drug, g in top.groupby('product_name', observed=True):
    if len(g) >= MIN_CELLS:
        rows[drug] = g[mpcols].mean() - veh_mean
        ncells[drug] = len(g)
raw = pd.DataFrame(rows).T[mpcols]                       # drugs x 67
ncells = pd.Series(ncells)
print(f"drugs at top dose with >={MIN_CELLS} cells: {raw.shape[0]}")

# ---- specificity correction: divide by per-drug mean-abs-shift over ALL 67 ----
denom = raw.abs().mean(axis=1)
active = denom >= DENOM_FLOOR
print(f"drugs excluded as inactive (mean-abs-shift < {DENOM_FLOOR}): {int((~active).sum())}")
raw = raw[active]; denom = denom[active]; ncells = ncells[active]
corrected = raw.div(denom, axis=0)                       # dimensionless specificity

# ---- display MP set: expressed (>0.10) + forced cell cycle ----
expressed = [m for m in mpcols if veh_mean[m] > 0.10]
disp = [m for m in mpcols if (m in expressed) or (m in CELLCYCLE)]
print(f"display MPs: {len(disp)} (expressed {len(expressed)} + forced cell-cycle)")

# ---- save full tables ----
raw.to_csv(f"{RESULTS}/drugMP_raw_shift_topdose.csv")
corrected.to_csv(f"{RESULTS}/drugMP_specificity_corrected_topdose.csv")
veh_mean.to_frame('vehicle_mean').to_csv(f"{RESULTS}/MP_vehicle_means_all67.csv")

# ---- sparsity stats ----
M = corrected[disp]
frac_hit = (M.abs() > HIT).mean().mean()
hits = (M.abs() > HIT)
drug_hits = hits.any(axis=1)
print(f"\nSPARSITY on display set ({M.shape[0]} drugs x {M.shape[1]} MPs):")
print(f"  fraction of cells with |corrected|>{HIT}: {frac_hit:.3f}")
print(f"  drugs with >=1 specific hit: {int(drug_hits.sum())}/{M.shape[0]}")
print(f"  MPs hit by >=1 drug: {int(hits.any(axis=0).sum())}/{M.shape[1]}")

# hits table (long)
hl = (M[hits].stack().rename('corrected').reset_index()
        .rename(columns={'level_0':'drug','level_1':'MP'}))
hl['raw_shift'] = [raw.loc[d, m] for d, m in zip(hl['drug'], hl['MP'])]
hl['n_cells'] = ncells.reindex(hl['drug']).values
hl = hl.reindex(hl['corrected'].abs().sort_values(ascending=False).index)
hl.to_csv(f"{RESULTS}/specificity_hits.csv", index=False)
print("\nTop 15 specific (drug x MP) hits:")
print(hl.head(15).to_string(index=False))

# ---- heatmaps ----
# A: overview — all active drugs x display MPs
cg = sns.clustermap(M, cmap='RdBu_r', center=0, vmin=-4, vmax=4,
                    figsize=(max(8, .35*M.shape[1]+4), max(8, .12*M.shape[0]+2)),
                    xticklabels=True, yticklabels=(M.shape[0] <= 80),
                    cbar_kws={'label': 'specificity-corrected shift'})
cg.ax_heatmap.set_xlabel('meta-program'); cg.ax_heatmap.set_ylabel('drug (top dose)')
cg.savefig(f"{RESULTS}/heatmap_specificity_corrected_all.png", dpi=150)
plt.close()

# B: sparse view — only drugs with >=1 hit
Mh = M.loc[drug_hits]
if Mh.shape[0] >= 2:
    cg2 = sns.clustermap(Mh, cmap='RdBu_r', center=0, vmin=-4, vmax=4,
                         figsize=(max(8, .35*Mh.shape[1]+4), max(6, .25*Mh.shape[0]+2)),
                         xticklabels=True, yticklabels=True,
                         cbar_kws={'label': 'specificity-corrected shift'})
    cg2.ax_heatmap.set_xlabel('meta-program'); cg2.ax_heatmap.set_ylabel('drug')
    cg2.savefig(f"{RESULTS}/heatmap_specificity_corrected_hits.png", dpi=150)
    plt.close()

print("\nsaved -> ", RESULTS)
print("DONE_STEP6")
