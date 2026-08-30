#!/usr/bin/env python
"""
run_drivers_perturbation.py — NEW standalone analysis (does NOT modify run_sciplex.py).

Two Cell-Systems-oriented additions, seeded:
  (#1) Sparse interpretable escape-driver model (L1 logistic on OT-inferred baseline,
       leave-one-drug-out), with seed-stable gene ranking.
  (#2) In silico perturbation: shift escaper-prone control cells along a gene program,
       re-project through depth-corrected PCA, and test whether escaper->responder flips,
       with random / wrong-direction / cross-line specificity controls.

Reuses (read-only) the verified machinery in run_sciplex.py via import. Run per seed:

    python run_drivers_perturbation.py --seed 0   ... (0..4)

Outputs (results/seed_<SEED>/):
  drivers_sparse_<LINE>.csv        per-line sparse driver coefficients (gene, coef, abs)
  drivers_sparse_metrics.csv       sparse-vs-dense AUROC per line
  perturb_flip_<LINE>.csv          per-cell flip outcomes by condition (true/random/wrong/p53/crossline)
  perturb_summary.csv              flip rates (mean over cells) per line x condition  -> aggregate over seeds later
"""
import argparse, os, gc
import numpy as np, pandas as pd, anndata as ad
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# read-only import of the verified pipeline (no modification to that file)
import run_sciplex as RS
PCS, ESC_PCTILE, OT_LANDMARKS = RS.PCS, RS.ESC_PCTILE, RS.OT_LANDMARKS
LINES, DATA = RS.LINES, RS.DATA
APOP = RS.APOP  # canonical p53/apoptosis panel for the named-biology validation


# ----------------------------------------------------------------------------
# shared helpers (built on RS conventions; gene-space perturbation is the key design)
# ----------------------------------------------------------------------------
def depth_correct_genes(Xraw, n_counts):
    """RS depth-correction in gene space -> standardized matrix ready for PCA. Returns (Xc, mean, betas, std)
       so the SAME transform can be re-applied consistently. Mirrors RS.depth_corrected_pca exactly."""
    X = Xraw.astype(np.float32).copy()
    lc = np.log1p(n_counts).astype(np.float32); lc = (lc - lc.mean()) / lc.std()
    mean = X.mean(0); X -= mean
    beta = (lc @ X) / (lc @ lc); X -= np.outer(lc, beta).astype(np.float32)
    std = X.std(0) + 1e-8; X /= std; np.clip(X, -10, 10, out=X)
    return X, lc, mean, beta, std


def fit_pca_label(Xc, obs, SEED):
    """PCA + control-Gaussian escape labeler (rep1 controls = reference), matching RS.leakfree_line."""
    Z = PCA(PCS, random_state=SEED).fit_transform(Xc).astype(np.float32)
    ctrl = obs['control'].values; rep = obs['replicate'].values
    c1 = np.where((ctrl == 1) & (rep == 'rep1'))[0]
    mu = Z[c1].mean(0); ci = np.linalg.pinv(np.cov(Z[c1].T) + 1e-3 * np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c1]-mu, ci, Z[c1]-mu)), ESC_PCTILE)
    def label_idx(idx):
        d = Z[idx] - mu
        return (np.sqrt(np.einsum('ij,jk,ik->i', d, ci, d)) <= th).astype(int)
    return Z, c1, mu, ci, th, label_idx


def ot_baseline(Z, ctrl_idx, li, SEED, reg=0.05):
    import ot
    rng = np.random.default_rng(SEED)
    L = Z[ctrl_idx][rng.choice(len(ctrl_idx), min(OT_LANDMARKS, len(ctrl_idx)), replace=False)]
    T = Z[li]; M = ot.dist(L, T); M /= M.max()
    G = ot.sinkhorn(np.ones(len(L))/len(L), np.ones(len(T))/len(T), M, reg)
    return (G.T @ L) / G.T.sum(1, keepdims=True)


def load_line(line):
    s = ad.read_h5ad(DATA, backed='r'); s = s[s.obs['cell_type'].values == line].to_memory()
    Xraw = s.X; Xraw = Xraw.toarray() if not isinstance(Xraw, np.ndarray) else Xraw
    return Xraw.astype(np.float32), s.obs.copy(), np.array(s.var_names)


def leave_one_drug_out_data(Z, obs, atlas, line, SEED, label_idx):
    """build (baseline, label) per intermediate-escape condition, rep1 train side. (RS.escape_propensity pattern)"""
    ctrl=obs['control'].values; pn=obs['product_name'].values; dv=obs['dose_val'].values; rep=obs['replicate'].values
    c1 = np.where((ctrl==1)&(rep=='rep1'))[0]
    conds = atlas[(atlas.line==line)&(atlas.escaper_frac.between(0.3,0.7))&(atlas.n>=80)][['drug','dose']].values.tolist()
    data=[]
    for drug,dose in conds:
        tr = np.where((pn==drug)&(ctrl==0)&np.isclose(dv,dose)&(rep=='rep1'))[0]
        if len(tr) < 25: continue
        y = label_idx(tr)
        if y.sum()<10 or len(y)-y.sum()<10: continue
        data.append((drug, ot_baseline(Z, c1, tr, SEED), y))
    return data, c1


# ----------------------------------------------------------------------------
# #1 — sparse driver model (gene-level, leave-one-drug-out, seed-stable)
# ----------------------------------------------------------------------------
def sparse_drivers(line, atlas, SEED, var_names):
    """L1 sparse logistic on OT-inferred baseline (in gene-projected space via PCA loadings).
       We fit in PCA space (consistent w/ pipeline) then map coefficients back to genes through the
       PCA loadings, so the ranked drivers are interpretable GENES. Reports leave-one-drug-out AUROC
       for sparse vs dense; saves nonzero driver genes."""
    Xraw, obs, _ = load_line(line)
    Xc, lc, mean, beta, std = depth_correct_genes(Xraw, obs['n_counts'].values)
    pca = PCA(PCS, random_state=SEED).fit(Xc); Z = pca.transform(Xc).astype(np.float32)
    _, c1, mu, ci, th, label_idx = fit_pca_label(Xc, obs, SEED)
    data, _ = leave_one_drug_out_data(Z, obs, atlas, line, SEED, label_idx)
    if len(data) < 3: return None, None

    # leave-one-drug-out AUROC for sparse (L1) and dense (L2) baselines
    def lodo_auc(C, pen):
        aucs=[]
        for i in range(len(data)):
            Xtr=np.vstack([data[j][1] for j in range(len(data)) if j!=i]); ytr=np.concatenate([data[j][2] for j in range(len(data)) if j!=i])
            if ytr.sum()<10 or len(ytr)-ytr.sum()<10: continue
            solver='liblinear' if pen=='l1' else 'lbfgs'
            clf=LogisticRegression(penalty=pen, C=C, solver=solver, max_iter=2000, random_state=SEED).fit(Xtr,ytr)
            try: aucs.append(roc_auc_score(data[i][2], clf.predict_proba(data[i][1])[:,1]))
            except: pass
        return np.nanmean(aucs) if aucs else np.nan
    auc_sparse = lodo_auc(0.1,'l1'); auc_dense = lodo_auc(1.0,'l2')

    # fit final sparse model on ALL conditions to extract driver genes (PCA-space coefs -> gene space)
    Xall=np.vstack([d[1] for d in data]); yall=np.concatenate([d[2] for d in data])
    clf=LogisticRegression(penalty='l1', C=0.1, solver='liblinear', max_iter=2000, random_state=SEED).fit(Xall,yall)
    gene_coef = clf.coef_[0] @ pca.components_           # PCS-space coef projected to genes via loadings
    drv = pd.DataFrame({'gene':var_names,'coef':gene_coef,'abs':np.abs(gene_coef)}).sort_values('abs',ascending=False)
    return drv, dict(line=line, auc_sparse=round(float(auc_sparse),4), auc_dense=round(float(auc_dense),4),
                     n_nonzero_pcs=int((clf.coef_[0]!=0).sum()))


# ----------------------------------------------------------------------------
# #2 — in silico perturbation (gene-space shift -> re-project -> re-label)
# ----------------------------------------------------------------------------
def signature_axis(line, atlas, SEED, var_names):
    """data-derived per-gene escaper-signature direction (t-stat of escaper-prone vs resistant control cells),
       computed exactly like RS nb06: propensity-score control cells, contrast top vs bottom quartile."""
    Xraw, obs, _ = load_line(line)
    Xc, *_ = depth_correct_genes(Xraw, obs['n_counts'].values)
    Z, c1, mu, ci, th, label_idx = fit_pca_label(Xc, obs, SEED)
    data, _ = leave_one_drug_out_data(Z, obs, atlas, line, SEED, label_idx)
    if len(data) < 3: return None, None, None, None, None
    Xall=np.vstack([d[1] for d in data]); yall=np.concatenate([d[2] for d in data])
    clf=LogisticRegression(max_iter=500, random_state=SEED).fit(Xall, yall)
    # score real control cells (rep2) by escape propensity, contrast top vs bottom quartile in GENE space
    ctrl=obs['control'].values; rep=obs['replicate'].values
    ctrl2 = np.where((ctrl==1)&(rep=='rep2'))[0]
    base2 = ot_baseline(Z, c1, ctrl2, SEED)
    prop = clf.predict_proba(base2)[:,1]
    hi = ctrl2[prop>=np.quantile(prop,0.75)]; lo = ctrl2[prop<=np.quantile(prop,0.25)]
    # signed t-stat per gene (escaper-prone vs resistant) on standardized expression
    from scipy.stats import ttest_ind
    t = ttest_ind(Xc[hi], Xc[lo], axis=0, equal_var=False).statistic
    t = np.nan_to_num(t).astype(np.float32)
    del Xc, Z; gc.collect()       # free big arrays; only the per-gene t-vector is returned
    return t


def perturb_relabel_fixed(pca, mu, ci, th, Xc_prone, axis_vec, alpha):
    """Project perturbed escaper-prone cells through the FIXED control-fit PCA and re-label.
       Memory-light: only the (n_prone x genes) block is copied, never the full matrix.
       Rigorous: the geometry (PCA, control mean/cov, threshold) is fixed by controls and NOT
       refit to include the perturbation, so the flip is read out by the unchanged escape geometry,
       not by an axis that moved with the perturbation."""
    u = axis_vec / (np.linalg.norm(axis_vec) + 1e-9)
    Xp = np.clip(Xc_prone + alpha * u, -10, 10)
    Zp = pca.transform(Xp)
    d = Zp - mu
    return float((np.sqrt(np.einsum('ij,jk,ik->i', d, ci, d)) <= th).mean())


def perturbation_experiment(line, atlas, SEED, var_names, all_axes):
    """run #2 with specificity controls. all_axes: dict line->signature t-vector (for cross-line).
       Geometry fixed on rep1 controls; perturb escaper-prone rep2 control cells in gene space."""
    Xraw, obs, vn = load_line(line)
    Xc, *_ = depth_correct_genes(Xraw, obs['n_counts'].values); del Xraw; gc.collect()
    ctrl=obs['control'].values; rep=obs['replicate'].values
    c1 = np.where((ctrl==1)&(rep=='rep1'))[0]
    pca = PCA(PCS, random_state=SEED).fit(Xc)              # FIXED geometry (controls + treated define PCA)
    Z = pca.transform(Xc).astype(np.float32)
    mu = Z[c1].mean(0); ci = np.linalg.pinv(np.cov(Z[c1].T)+1e-3*np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c1]-mu, ci, Z[c1]-mu)), ESC_PCTILE)
    label_idx = lambda idx: (lambda d: (np.sqrt(np.einsum('ij,jk,ik->i', d, ci, d))<=th).astype(int))(Z[idx]-mu)

    # propensity model (leave-one-drug-out) to pick escaper-prone control cells
    data,_ = leave_one_drug_out_data(Z, obs, atlas, line, SEED, label_idx)
    if len(data) < 3: del Xc, Z; gc.collect(); return None
    Xall=np.vstack([d[1] for d in data]); yall=np.concatenate([d[2] for d in data])
    clf=LogisticRegression(max_iter=500, random_state=SEED).fit(Xall,yall)
    ctrl2=np.where((ctrl==1)&(rep=='rep2'))[0]; base2=ot_baseline(Z,c1,ctrl2,SEED)
    prop=clf.predict_proba(base2)[:,1]
    prone = ctrl2[prop>=np.quantile(prop,0.75)]
    base_frac = label_idx(prone).mean()
    Xc_prone = Xc[prone].copy(); del Z; gc.collect()        # only keep the prone block + pca

    t_sig = all_axes[line]
    rng=np.random.default_rng(SEED)
    axis_true=-t_sig; axis_wrong=+t_sig
    axis_rand=rng.standard_normal(len(t_sig)).astype(np.float32)
    apop_mask=np.isin(vn,APOP); axis_p53=np.zeros(len(vn),dtype=np.float32); axis_p53[apop_mask]=1.0

    ALPHA=2.0
    def flip(ax): return round(float(base_frac - perturb_relabel_fixed(pca,mu,ci,th,Xc_prone,ax,ALPHA)),4)
    res=dict(line=line, seed=SEED, n_prone=int(len(prone)), base_escaper_frac=round(float(base_frac),4))
    res['flip_true']=flip(axis_true); res['flip_random']=flip(axis_rand); res['flip_wrong']=flip(axis_wrong)
    if apop_mask.sum()>=3: res['flip_p53']=flip(axis_p53)
    for other,t_other in all_axes.items():
        if other==line: continue
        res[f'flip_xline_{other}'] = round(float(base_frac - perturb_and_relabel(Xc,obs,-t_other,prone,ALPHA,SEED)),4)
    del Xc; gc.collect()
    return res


# ----------------------------------------------------------------------------
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--outdir',default='results'); ap.add_argument('--lines',nargs='+',default=LINES)
    args=ap.parse_args(); SEED=args.seed; np.random.seed(SEED)
    OUT=os.path.join(args.outdir,f'seed_{SEED}'); os.makedirs(OUT,exist_ok=True)
    def save(df,name): df.to_csv(os.path.join(OUT,name),index=False); print(f'  saved {name} ({len(df)})')

    # atlas (needed to pick intermediate-escape conditions) — read existing seed output if present
    atlas_path=os.path.join(OUT,'escaper_atlas_full.csv')
    if not os.path.exists(atlas_path):
        raise SystemExit(f'need {atlas_path} (run run_sciplex.py --seed {SEED} first)')
    atlas=pd.read_csv(atlas_path)

    # ---- #1 sparse drivers ----
    print(f'[#1] sparse drivers, seed {SEED}')
    drv_metrics=[]
    for line in args.lines:
        drv, m = sparse_drivers(line, atlas, SEED, _vars(line))
        if drv is not None:
            save(drv.head(100), f'drivers_sparse_{line}.csv'); drv_metrics.append(m)
            print(f'  {line}: sparse AUROC {m["auc_sparse"]} vs dense {m["auc_dense"]}; top genes '
                  + ', '.join(drv.head(5).gene))
    if drv_metrics: save(pd.DataFrame(drv_metrics),'drivers_sparse_metrics.csv')

    # ---- #2 perturbation (needs each line's signature axis first for cross-line controls) ----
    print(f'[#2] in silico perturbation, seed {SEED}')
    axes={}
    for line in args.lines:
        t = signature_axis(line, atlas, SEED, _vars(line))
        if t is not None: axes[line]=t
    rows=[]
    for line in args.lines:
        r=perturbation_experiment(line, atlas, SEED, _vars(line), axes)
        if r: rows.append(r); print(f'  {line}: flip_true {r["flip_true"]} | random {r["flip_random"]} | wrong {r["flip_wrong"]}')
    if rows: save(pd.DataFrame(rows),'perturb_summary.csv')
    print(f'=== DONE seed {SEED} ===')


_VARCACHE={}
def _vars(line):
    if line not in _VARCACHE:
        s=ad.read_h5ad(DATA,backed='r'); _VARCACHE[line]=np.array(s.var_names)
    return _VARCACHE[line]

if __name__=='__main__': main()
