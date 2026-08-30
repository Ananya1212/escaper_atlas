#!/usr/bin/env python
"""
depth_correction_stability.py — per-line check that escape is stable to depth correction.

For each sci-Plex line, computes per-(drug,dose) escaper fractions in (a) the uncorrected
standardized-PCA embedding and (b) the depth-corrected embedding, then reports the Spearman
rank correlation between them. High correlation in every line shows the escape pattern is not
created by depth correction (generalizes the A549 HDAC/trametinib worked example).

    python depth_correction_stability.py            # all three lines
    python depth_correction_stability.py MCF7       # one line (memory-limited runs)

Reuses run_sciplex.py read-only. Output: results/depth_correction_stability_3lines.csv
"""
import sys, os, csv
import numpy as np, anndata as ad
sys.path.insert(0, os.path.dirname(__file__) or '.')
import run_sciplex as RS
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

PCS, ESC, MINC = RS.PCS, RS.ESC_PCTILE, RS.MIN_CELLS
DATA = RS.DATA
OUT = 'results/depth_correction_stability_3lines.csv'


def escaper_fractions(Z, ctrl, pn, dv):
    c = np.where(ctrl == 1)[0]
    mu = Z[c].mean(0); ci = np.linalg.pinv(np.cov(Z[c].T) + 1e-3 * np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c] - mu, ci, Z[c] - mu)), ESC)
    out = {}
    for d in [x for x in np.unique(pn) if x != 'control']:
        for dose in [0.001, 0.01, 0.1, 1.0]:
            li = np.where((pn == d) & (ctrl == 0) & np.isclose(dv, dose))[0]
            if len(li) >= MINC:
                dd = Z[li] - mu; md = np.sqrt(np.einsum('ij,jk,ik->i', dd, ci, dd))
                out[(d, dose)] = float((md <= th).mean())
    return out


def one_line(LINE):
    s = ad.read_h5ad(DATA, backed='r'); s = s[s.obs['cell_type'].values == LINE].to_memory()
    o = s.obs; X = s.X; X = X.toarray() if not isinstance(X, np.ndarray) else X; X = X.astype(np.float32)
    nc = o['n_counts'].values.astype(float)
    ctrl = o['control'].values; pn = o['product_name'].values; dv = o['dose_val'].values

    # (a) UNCORRECTED: standardize, PCA (no depth regression)
    Xu = X.copy(); Xu -= Xu.mean(0); Xu /= (Xu.std(0) + 1e-8); np.clip(Xu, -10, 10, out=Xu)
    Zu = PCA(PCS, random_state=0).fit_transform(Xu); del Xu
    frac_u = escaper_fractions(Zu, ctrl, pn, dv); del Zu

    # (b) DEPTH-CORRECTED: regress log counts out, then PCA
    lc = np.log1p(nc); lc = (lc - lc.mean()) / lc.std()
    Xc = X; Xc -= Xc.mean(0); beta = (lc @ Xc) / (lc @ lc); Xc -= np.outer(lc, beta).astype(np.float32)
    Xc /= (Xc.std(0) + 1e-8); np.clip(Xc, -10, 10, out=Xc)
    Zc = PCA(PCS, random_state=0).fit_transform(Xc); del Xc, X
    frac_c = escaper_fractions(Zc, ctrl, pn, dv); del Zc

    keys = sorted(set(frac_u) & set(frac_c))
    a = np.array([frac_u[k] for k in keys]); b = np.array([frac_c[k] for k in keys])
    rho = spearmanr(a, b).correlation
    new = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['line', 'n_conditions', 'spearman_uncorrected_vs_corrected',
                        'mean_escfrac_uncorrected', 'mean_escfrac_corrected'])
        w.writerow([LINE, len(keys), round(rho, 3), round(a.mean(), 3), round(b.mean(), 3)])
    print(f'{LINE}: Spearman(uncorrected vs depth-corrected escaper fraction) = {rho:.3f} '
          f'over {len(keys)} conditions; mean escfrac {a.mean():.3f} -> {b.mean():.3f}')


if __name__ == '__main__':
    lines = sys.argv[1:] or RS.LINES
    for L in lines:
        one_line(L)
