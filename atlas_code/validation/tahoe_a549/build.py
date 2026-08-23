#!/n/groups/patel/adithya/acenv/bin/python
"""Tahoe-100M A549 build — memory-smart: stream ONLY A549 (CVCL_0023) cells.
Tahoe expression = raw counts in (gene_token, count) lists with a CLS marker as
element 0 (token 1, value -2) which is dropped. Maps token_id->gene_symbol, builds
cells x genes CSR, normalizes IDENTICALLY to SciPlex (CP10k->log1p), scores 67 MPs.
Saves adata_A549_raw.h5ad + adata_A549_normalized.h5ad.
"""
import pyarrow.dataset as ds, pyarrow.compute as pc
import numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, anndata as ad, re, os, time
sc.settings.verbosity = 0

BASE = "/n/scratch/users/a/adm808/cancer_atlas/tahoe/Tahoe-100M"
OUT  = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/tahoe/A549"
MP_CSV = "/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
CVCL = "CVCL_0023"
os.makedirs(OUT, exist_ok=True)

# ---- gene token -> column / symbol ----
gm = pd.read_parquet(f"{BASE}/metadata/gene_metadata.parquet")
NG = len(gm); maxtok = int(gm.token_id.max())
tok2col = np.full(maxtok + 1, -1, np.int32)
tok2col[gm.token_id.values] = np.arange(NG, dtype=np.int32)
symbols = gm.gene_symbol.astype(str).to_numpy()

# ---- sample -> concentration (uM) ----
sm = pd.read_parquet(f"{BASE}/metadata/sample_metadata.parquet")
def parse_conc(s):
    m = re.search(r",\s*([0-9.]+),\s*'([A-Za-z]+)'", str(s)); return float(m.group(1)) if m else np.nan
sm["conc"] = sm.drugname_drugconc.map(parse_conc)
samp2conc = dict(zip(sm["sample"], sm["conc"]))

# ---- filtered stream: A549 only ----
dset = ds.dataset(f"{BASE}/data", format="parquet")
scanner = dset.scanner(columns=["genes","expressions","drug","sample","BARCODE_SUB_LIB_ID","plate"],
                       filter=pc.field("cell_line_id") == CVCL, batch_size=20000)
rows_l, cols_l, data_l = [], [], []
o_drug, o_samp, o_bc, o_plate = [], [], [], []
cell0 = 0; t0 = time.time()
for batch in scanner.to_batches():
    nb = batch.num_rows
    if nb == 0: continue
    genes, expr = batch.column("genes"), batch.column("expressions")
    lengths = pc.list_value_length(genes).to_numpy(zero_copy_only=False).astype(np.int64)
    flat_g = pc.list_flatten(genes).to_numpy(zero_copy_only=False)
    flat_e = pc.list_flatten(expr).to_numpy(zero_copy_only=False)
    starts = np.zeros(nb, np.int64); np.cumsum(lengths[:-1], out=starts[1:])
    mask = np.ones(flat_g.shape[0], bool); mask[starts] = False          # drop CLS (first of each row)
    toks, vals = flat_g[mask], flat_e[mask]
    rows = np.repeat(np.arange(cell0, cell0 + nb), lengths - 1)
    cols = tok2col[toks]
    keep = cols >= 0
    rows_l.append(rows[keep].astype(np.int32)); cols_l.append(cols[keep].astype(np.int32)); data_l.append(vals[keep].astype(np.float32))
    o_drug += batch.column("drug").to_pylist(); o_samp += batch.column("sample").to_pylist()
    o_bc += batch.column("BARCODE_SUB_LIB_ID").to_pylist(); o_plate += batch.column("plate").to_pylist()
    cell0 += nb
    if cell0 % 200000 < 20000:
        print(f"  ...{cell0:,} A549 cells, {sum(a.size for a in data_l)/1e9:.2f}B nnz, {time.time()-t0:.0f}s", flush=True)
ncells = cell0
print(f"[build] A549 cells={ncells:,}, assembling CSR ({time.time()-t0:.0f}s)", flush=True)
rows = np.concatenate(rows_l); cols = np.concatenate(cols_l); data = np.concatenate(data_l)
del rows_l, cols_l, data_l
X = sp.coo_matrix((data, (rows, cols)), shape=(ncells, NG)).tocsr()
del rows, cols, data

obs = pd.DataFrame({"drug": o_drug, "sample": o_samp, "BARCODE_SUB_LIB_ID": o_bc, "plate": o_plate})
obs["conc"] = obs["sample"].map(samp2conc)
obs.loc[obs["drug"] == "DMSO_TF", "conc"] = 0.0
obs["control"] = obs["drug"] == "DMSO_TF"
obs.index = pd.Index(obs["BARCODE_SUB_LIB_ID"].astype(str))
A = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(symbols)))
A.var_names_make_unique()
A.layers["counts"] = A.X.copy()

# ---- sanity: raw counts ----
sl = A.X[:500].toarray(); nz = sl[sl != 0]
print(f"[sanity] raw .X: min {sl.min():.1f} max {sl.max():.1f} | integer frac {np.mean(np.isclose(nz, np.round(nz))):.3f} (expect ~1.0)")
print(f"[sanity] dose breakdown:\n{obs['conc'].value_counts(dropna=False).to_string()}")
print(f"[sanity] DMSO_TF (control) cells: {int(obs['control'].sum()):,}")
A.write(f"{OUT}/adata_A549_raw.h5ad")
print(f"[build] saved raw -> {OUT}/adata_A549_raw.h5ad", flush=True)

# ---- normalize IDENTICALLY to SciPlex: CP10k -> log1p ----
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
print(f"[build] normalized: .X max {A.X.max():.3f}", flush=True)

# ---- score 67 MPs (same as SciPlex build) ----
mp = pd.read_csv(MP_CSV)
for m in mp.columns:
    sig = [g for g in mp[m].dropna().astype(str) if g in A.var_names]
    sc.tl.score_genes(A, sig, score_name=m, use_raw=False)
A.write(f"{OUT}/adata_A549_normalized.h5ad")
print(f"[build] saved normalized + 67 MP scores -> {OUT}/adata_A549_normalized.h5ad")
print("DONE_BUILD")
