#!/usr/bin/env python
"""
depth_count_diagnostic.py — per-line dropout-artifact check for the depth-correction note.

For each sci-Plex line, compares the median total counts of escaper vs responder treated cells
in the depth-corrected embedding. If escapers had LOWER counts, escape could be a dropout artifact;
we observe the opposite (escapers modestly HIGHER), across all three lines. Saves a per-line CSV.

    python depth_count_diagnostic.py            # all three lines
    python depth_count_diagnostic.py MCF7       # one line (e.g. to finish a memory-limited run)

Reuses run_sciplex.py (read-only). Output: results/depth_count_diagnostic_3lines.csv
"""
import sys, os, csv
import numpy as np, anndata as ad
sys.path.insert(0, os.path.dirname(__file__) or '.')
import run_sciplex as RS
from sklearn.decomposition import PCA

PCS, ESC, DATA = RS.PCS, RS.ESC_PCTILE, RS.DATA
OUT = 'results/depth_count_diagnostic_3lines.csv'


def one_line(LINE):
    s = ad.read_h5ad(DATA, backed='r'); s = s[s.obs['cell_type'].values == LINE].to_memory()
    o = s.obs; X = s.X; X = X.toarray() if not isinstance(X, np.ndarray) else X; X = X.astype(np.float32)
    nc = o['n_counts'].values.astype(float)
    lc = np.log1p(nc); lc = (lc - lc.mean()) / lc.std()
    Xc = X; Xc -= Xc.mean(0); beta = (lc @ Xc) / (lc @ lc); Xc -= np.outer(lc, beta).astype(np.float32)
    Xc /= (Xc.std(0) + 1e-8); np.clip(Xc, -10, 10, out=Xc)
    Z = PCA(PCS, random_state=0).fit_transform(Xc); del X, Xc
    ctrl = o['control'].values; c = np.where(ctrl == 1)[0]
    mu = Z[c].mean(0); ci = np.linalg.pinv(np.cov(Z[c].T) + 1e-3 * np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c] - mu, ci, Z[c] - mu)), ESC)
    ti = np.where(ctrl == 0)[0]
    md = np.sqrt(np.einsum('ij,jk,ik->i', Z[ti] - mu, ci, Z[ti] - mu))
    esc = ti[md <= th]; resp = ti[md > th]
    me, mr = np.median(nc[esc]), np.median(nc[resp])
    new = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['line', 'n_esc', 'n_resp', 'median_counts_escaper', 'median_counts_responder', 'ratio'])
        w.writerow([LINE, len(esc), len(resp), round(me), round(mr), round(me / mr, 3)])
    print(f'{LINE}: escaper median counts {me:.0f} vs responder {mr:.0f} (ratio {me/mr:.2f})')


if __name__ == '__main__':
    lines = sys.argv[1:] or RS.LINES
    for L in lines:
        one_line(L)
