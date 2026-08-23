#!/n/groups/patel/adithya/acenv/bin/python
"""SciPlex A549 pilot — Step 1: inspect the small files BEFORE streaming the COO.
Goal: locate cell_line / drug / dose / vehicle columns and labels, confirm gene
symbols, and produce the A549 matrix-column index list for the stream.
Outputs a small .npz of A549 column indices + a tsv of A549 metadata for step 2.
"""
import pandas as pd, numpy as np, gzip, os
pd.set_option('display.max_columns', 80); pd.set_option('display.width', 240)

D = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/sciplex3"
F_MTX  = f"{D}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz"
F_CELL = f"{D}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz"
F_GENE = f"{D}/GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz"
F_PDAT = f"{D}/GSM4150378_sciPlex3_pData.txt.gz"
OUT_IDX = f"{D}/A549/a549_colindex.npz"          # scratch: keep artifacts off home
OUT_MD  = f"{D}/A549/a549_metadata.parquet"

# ---- genes ----
genes = pd.read_csv(F_GENE, sep=r'\s+')
print("gene.annotations columns:", list(genes.columns), "| n:", len(genes))
print("  has Ensembl id + symbol?:", {'id','gene_short_name'} <= set(genes.columns))

# ---- cell.annotations = matrix COLUMN order (position j -> matrix col j, 1-based) ----
cellann = pd.read_csv(F_CELL, sep=r'\s+', header=None, names=['barcode','run'])
print("\ncell.annotations: n rows (=matrix cols):", len(cellann),
      "| unique barcodes:", cellann['barcode'].nunique(),
      "| run labels:", cellann['run'].unique()[:5])

# ---- pData (rich metadata), strip quoted headers/values ----
pdat = pd.read_csv(F_PDAT, sep=r'\s+')
pdat.columns = [c.strip('"') for c in pdat.columns]
for c in pdat.select_dtypes(include='object').columns:
    pdat[c] = pdat[c].astype(str).str.strip('"')
print("\npData: n rows:", len(pdat), "| n cols:", pdat.shape[1])
print("pData columns:\n", list(pdat.columns))

# barcode column in pData
bc_col = 'cell' if 'cell' in pdat.columns else pdat.columns[0]
print("\npData barcode col:", bc_col, "| unique:", pdat[bc_col].nunique())

# ---- the four load-bearing columns ----
print("\n--- cell_type ---"); print(pdat['cell_type'].value_counts(dropna=False).to_string())
for col in ['drug_dose','dose','vehicle','time_point','replicate','catalog_number','product_name','treatment']:
    if col in pdat.columns:
        vc = pdat[col].value_counts(dropna=False)
        print(f"\n--- {col} --- (n_unique={vc.size})")
        print(vc.head(8).to_string())

# ---- VEHICLE / CONTROL labeling (the load-bearing check), within A549 ----
a549 = pdat[pdat['cell_type'] == 'A549'].copy()
print("\n================ A549 control/vehicle resolution ================")
print("A549 total cells in pData:", len(a549))
if 'vehicle' in a549.columns:
    print("\nA549 'vehicle' value_counts:\n", a549['vehicle'].value_counts(dropna=False).to_string())
if 'dose' in a549.columns:
    print("\nA549 dose==0 cells:", int((pd.to_numeric(a549['dose'], errors='coerce')==0).sum()))
if 'drug_dose' in a549.columns:
    veh_like = a549['drug_dose'].astype(str).str.contains('ehicle|DMSO|control|Control', regex=True)
    print("A549 drug_dose looks vehicle/DMSO/control:", int(veh_like.sum()))
    print("  example such labels:", a549.loc[veh_like,'drug_dose'].unique()[:5])

# ---- Build A549 matrix-column index list by joining cell.annotations order -> pData ----
md = cellann.merge(pdat, left_on='barcode', right_on=bc_col, how='left')
md['matrix_col'] = np.arange(1, len(md)+1)              # 1-based matrix column
a549_mask = (md['cell_type'] == 'A549')
a549_idx = md.loc[a549_mask, 'matrix_col'].to_numpy()
print("\n================ A549 column index for the stream ================")
print("A549 matrix columns (positional, from cell.annotations order):", a549_idx.size)
print("nan cell_type among all matrix cols:", int(md['cell_type'].isna().sum()), "(dropped)")
os.makedirs(f"{D}/A549", exist_ok=True)
np.savez(OUT_IDX, a549_cols=a549_idx)
md.loc[a549_mask].to_parquet(OUT_MD)
print("saved:", OUT_IDX, "and", OUT_MD)
