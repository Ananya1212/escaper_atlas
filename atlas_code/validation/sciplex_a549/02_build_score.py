#!/n/groups/patel/adithya/acenv/bin/python
"""SciPlex A549 pilot — Steps 2-5.
2) Stream UMI COO keeping ONLY A549 columns -> cells x genes AnnData (raw counts).
3) Orient-check + n.umi sanity check (matrix row sums == pData n.umi).
4) CP10k -> log1p normalize.
5) Score 67 MPs (sc.tl.score_genes, on symbols); report the 5 diagnostics. STOP.
"""
import numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, anndata as ad, gzip, time, os
sc.settings.verbosity = 0

D = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/sciplex3"
F_MTX  = f"{D}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz"
F_GENE = f"{D}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz"
MP_CSV = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
A549_IDX = f"{D}/A549/a549_colindex.npz"
A549_MD  = f"{D}/A549/a549_metadata.parquet"
RESULTS  = "/n/scratch/users/a/adm808/cancer_atlas/results/A549/sciplex"  # tables/figures here, never home
A549DIR  = f"{D}/A549"   # save staged objects here so we never re-stream
OUT_RAW  = f"{A549DIR}/adata_A549_raw.h5ad"          # all A549, raw counts (244k cells)
OUT_NORM = f"{A549DIR}/adata_A549_normalized.h5ad"   # 24h, CP10k->log1p, + 67 MP scores (162k cells)
OUT_H5   = OUT_NORM
NCOLS_TOTAL = 799317
os.makedirs(A549DIR, exist_ok=True)

genes = pd.read_csv(F_GENE, sep=r'\s+')
symbols = genes['gene_short_name'].astype(str).to_numpy()
NGENES = len(symbols)

a549_cols = np.load(A549_IDX)['a549_cols'].astype(np.int64)   # 1-based, increasing
keep_map = np.full(NCOLS_TOTAL + 1, -1, dtype=np.int64)
keep_map[a549_cols] = np.arange(a549_cols.size)               # orig col -> new 0-based A549 col
nA = a549_cols.size
print(f"[2] streaming COO; A549 target cols={nA}, genes={NGENES}", flush=True)

rows_g, cols_c, vals = [], [], []   # gene(0-based), cell(0-based A549), count
maxg = maxc = 0; t0 = time.time(); nlines = 0
reader = pd.read_csv(F_MTX, sep=r'\s+', header=None, names=['g','c','x'],
                     dtype=np.int32, chunksize=20_000_000)
for ch in reader:
    g = ch['g'].to_numpy(); c = ch['c'].to_numpy(); x = ch['x'].to_numpy()
    nlines += g.size
    maxg = max(maxg, int(g.max())); maxc = max(maxc, int(c.max()))
    newc = keep_map[c]
    m = newc >= 0
    if m.any():
        rows_g.append(g[m] - 1); cols_c.append(newc[m]); vals.append(x[m])
    print(f"    ...{nlines/1e6:.0f}M lines, kept so far {sum(a.size for a in vals)/1e6:.0f}M nnz, {time.time()-t0:.0f}s", flush=True)

print(f"[2] matrix max gene_idx={maxg} (expect {NGENES}), max cell_idx={maxc} (expect {NCOLS_TOTAL})", flush=True)
rows_g = np.concatenate(rows_g); cols_c = np.concatenate(cols_c); vals = np.concatenate(vals)
X = sp.coo_matrix((vals, (cols_c, rows_g)), shape=(nA, NGENES)).tocsr()   # cells x genes

md = pd.read_parquet(A549_MD).reset_index(drop=True)        # already in a549_cols order
assert len(md) == nA
A = ad.AnnData(X=X.astype(np.float32),
               obs=md.set_index('barcode'),
               var=pd.DataFrame({'gene_short_name': symbols,
                                 'ensembl': genes['id'].to_numpy()}))
A.var_names = symbols; A.var_names_make_unique()
A.layers['counts'] = A.X.copy()
A.write_h5ad(OUT_RAW)                      # checkpoint raw counts so the COO stream runs only once
print(f"[2] saved raw-counts checkpoint -> {OUT_RAW}", flush=True)

# ---- 24h only for the pilot (filter BEFORE scoring so control reference = 24h pop) ----
A.obs['time_point_num'] = pd.to_numeric(A.obs['time_point'], errors='coerce')
A = A[A.obs['time_point_num'] == 24].copy()
print(f"[D1] adata.shape (cells x genes), 24h only = {A.shape}", flush=True)

# ---- [3] orientation smoke test + n.umi sanity ----
def expr_frac(sym):
    if sym in A.var_names:
        col = A[:, sym].layers['counts']
        return float((col > 0).mean())
    return None
print("[D-orient] lung markers (frac A549 cells expressing):",
      {s: (None if expr_frac(s) is None else round(expr_frac(s), 3)) for s in ['NKX2-1','NAPSA','SFTPC','EPCAM']})
print("[D-orient] housekeeping:",
      {s: (None if expr_frac(s) is None else round(expr_frac(s), 3)) for s in ['ACTB','GAPDH']})

rowsum = np.asarray(A.layers['counts'].sum(1)).ravel()
numi = pd.to_numeric(A.obs['n.umi'], errors='coerce').to_numpy()
agree = np.mean(np.isclose(rowsum, numi, rtol=0, atol=0.5))
print(f"[D3] n.umi sanity: fraction cells where matrix rowsum == pData n.umi = {agree:.4f}")
print(f"     example rowsum vs n.umi (first 5): {list(zip(rowsum[:5].astype(int), numi[:5].astype(int)))}")

# ---- [4] normalize CP10k -> log1p ----
sc.pp.normalize_total(A, target_sum=1e4)
sc.pp.log1p(A)
print("[4] normalized: .X max %.3f (log1p CP10k)" % A.X.max())

# ---- [5] score 67 MPs ----
mp = pd.read_csv(MP_CSV)
present = set(A.var_names)
cov = {}
for col in mp.columns:
    sig = [g for g in mp[col].dropna().astype(str) if g and g != 'nan']
    inter = [g for g in sig if g in present]
    cov[col] = len(inter)
    if len(inter) >= 1:
        sc.tl.score_genes(A, inter, score_name=col, ctrl_size=50, use_raw=False)
cov = pd.Series(cov)
print(f"[D5] MP coverage on scored object: median {cov.median():.0f}/50, "
      f"MPs scored {(cov>=1).sum()}/67, MPs>=10genes {(cov>=10).sum()}/67")

# ---- [D-veh] vehicle counts by timepoint ----
veh = A.obs['vehicle'].astype(str)
print("[D2] A549 vehicle cells:", int((veh=='True').sum()),
      "| by time_point:\n", A.obs.loc[veh=='True','time_point'].value_counts().to_string())

# ---- [D4] positive control: cell-cycle MP drop under antiproliferatives; Alveolar at baseline ----
TOPDOSE = 10000.0
is_veh = veh == 'True'
mp_cc = 'MP1 Cell Cycle - G2/M'
# vehicle mean (matched broadly; both timepoints present in vehicle)
veh_cc = A.obs.loc[is_veh, mp_cc].mean()
rows = []
sub = A.obs[(pd.to_numeric(A.obs['dose'], errors='coerce')==TOPDOSE)]
for drug, g in sub.groupby('product_name'):
    if len(g) >= 30:
        rows.append((drug, len(g), g[mp_cc].mean() - veh_cc))
cc = pd.DataFrame(rows, columns=['drug','n','dG2M_vs_veh']).sort_values('dG2M_vs_veh')
print(f"\n[D4] positive control — G2/M shift vs vehicle at top dose (most-negative = strongest arrest):")
print(cc.head(8).to_string(index=False))
alv = 'MP44 Alveolar'
print(f"\n[D4] Alveolar (MP44) baseline in A549 vehicle: mean score = {A.obs.loc[is_veh, alv].mean():.4f} "
      f"(coverage {cov[alv]}/50); cross-MP vehicle mean for ref = {A.obs.loc[is_veh, list(mp.columns)].mean().mean():.4f}")

A.write_h5ad(OUT_H5)
print("\nsaved scored object ->", OUT_H5)
print("DONE_STEP5")
