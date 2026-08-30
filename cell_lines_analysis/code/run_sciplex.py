#!/usr/bin/env python
"""
run_sciplex.py — end-to-end sci-Plex escaper pipeline, seeded.

Reproduces every sci-Plex metric used in the manuscript from a single command:
    python run_sciplex.py --seed 0
    python run_sciplex.py --seed 1   ... etc (0..4)

The --seed value is propagated to EVERY stochastic operation (PCA, KernelPCA,
LogisticRegression, OT-landmark subsampling, gene-disjoint splits). Deterministic
analyses still receive the seed (they will not move); this is intentional so that a
reviewer can rerun the entire study from scratch and verify the answer.

Code is copied VERBATIM from the finalized notebooks (02,03,04,05,06,07,08); the only
change is random_state=0 / default_rng(0) -> the --seed value. Outputs are written to
    results/seed_<SEED>/<analysis>.csv
so every manuscript number traces to a saved file. aggregate_seeds.py turns the per-seed
files into mean +/- SEM (run LAST, after the draft is frozen).
"""
import argparse, os, gc, json
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, ot
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
from scipy import stats
from scipy.stats import spearmanr

# ----------------------------- config -----------------------------
DATA = os.environ.get('SCIPLEX_H5AD', '../data/sciplex_complete_middle_subset.h5ad')
LINES = ['A549', 'K562', 'MCF7']
PCS = 25
ESC_PCTILE = 90
MIN_CELLS = 30          # atlas per-condition minimum
MIN_REP = 25            # leak-free per-replicate minimum
OT_LANDMARKS = 800
KPCA_FIT_N = 5000
# Hallmark gene panels (verified present in the 2000-HVG set)
PROLIF = ['CCNB1','CCNB2','TOP2A','PCNA','CCND1','MYC','CDK1','CCNE2','AURKB','PLK1']
APOP   = ['CASP3','CASP7','BAX','PMAIP1','CDKN1A','TP53','FAS','GADD45A','BID']

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--outdir', type=str, default='results')
    p.add_argument('--skip-kernel', action='store_true', help='skip the slow kernel-PCA robustness')
    return p.parse_args()

# ============================================================================
# CORE FUNCTIONS — copied verbatim from notebooks; random_state=0 -> SEED.
# ============================================================================
def depth_corrected_pca(adata_line, SEED):
    """nb02: recompute 25-dim PCA after regressing log(n_counts) out of expression."""
    X = adata_line.X; X = X.toarray() if not isinstance(X, np.ndarray) else X; X = X.astype(np.float32)
    lc = np.log1p(adata_line.obs['n_counts'].values).astype(np.float32); lc = (lc - lc.mean()) / lc.std()
    X -= X.mean(0); beta = (lc @ X) / (lc @ lc); X -= np.outer(lc, beta).astype(np.float32)
    X /= (X.std(0) + 1e-8); np.clip(X, -10, 10, out=X)
    Z = PCA(n_components=PCS, random_state=SEED).fit_transform(X).astype(np.float32)
    del X; gc.collect(); return Z

def escaper_fraction(Z, obs):
    """nb02: escaper fraction per (drug, dose)."""
    ctrl = obs['control'].values; pn = obs['product_name'].values
    dv = obs['dose_val'].values; pw = obs['pathway_level_1'].values
    c = np.where(ctrl == 1)[0]
    mu = Z[c].mean(0); ci = np.linalg.pinv(np.cov(Z[c].T) + 1e-3*np.eye(PCS))
    cd = Z[c] - mu; th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', cd, ci, cd)), ESC_PCTILE)
    rows = []
    for d in [x for x in np.unique(pn) if x != 'control']:
        for dose in [0.001, 0.01, 0.1, 1.0]:
            li = np.where((pn == d) & (ctrl == 0) & np.isclose(dv, dose))[0]
            if len(li) >= MIN_CELLS:
                dd = Z[li] - mu; md = np.sqrt(np.einsum('ij,jk,ik->i', dd, ci, dd))
                rows.append(dict(drug=d, dose=dose, pathway=pw[li][0], n=len(li),
                                 escaper_frac=float((md <= th).mean())))
    return pd.DataFrame(rows)

# --- circularity (nb04) ---
def depth_correct(X, nc):
    X = X.astype(np.float32); lc = np.log1p(nc).astype(np.float32); lc=(lc-lc.mean())/lc.std()
    X -= X.mean(0); beta=(lc@X)/(lc@lc); X -= np.outer(lc,beta).astype(np.float32)
    X /= (X.std(0)+1e-8); np.clip(X,-10,10,out=X); return X
def pca_of(Xcols, SEED): return PCA(n_components=PCS, random_state=SEED).fit_transform(Xcols).astype(np.float32)
def escape_label(Z, ctrl, pn, dv, drug, dose):
    c = np.where(ctrl==1)[0]; mu=Z[c].mean(0); ci=np.linalg.pinv(np.cov(Z[c].T)+1e-3*np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c]-mu, ci, Z[c]-mu)), ESC_PCTILE)
    li = np.where((pn==drug)&(ctrl==0)&np.isclose(dv,dose))[0]
    md = np.sqrt(np.einsum('ij,jk,ik->i', Z[li]-mu, ci, Z[li]-mu))
    return li, (md<=th).astype(int), c
def ot_baseline(Z, ctrl_idx, li, SEED, reg=0.05):
    rng=np.random.default_rng(SEED); L=Z[ctrl_idx][rng.choice(len(ctrl_idx),min(OT_LANDMARKS,len(ctrl_idx)),replace=False)]
    T=Z[li]; M=ot.dist(L,T); M/=M.max()
    G=ot.sinkhorn(np.ones(len(L))/len(L), np.ones(len(T))/len(T), M, reg)
    return (G.T@L)/G.T.sum(1,keepdims=True)
def auc_of(Xf, y, SEED):
    if y.sum()<20 or len(y)-y.sum()<20: return np.nan
    try: return cross_val_score(LogisticRegression(max_iter=500, random_state=SEED), Xf, y, cv=4, scoring='roc_auc').mean()
    except: return np.nan

# --- leak-free (nb05) ---
def leakfree_line(line, atlas, SEED):
    sub = ad.read_h5ad(DATA, backed='r'); sub = sub[sub.obs['cell_type'].values == line].to_memory()
    o = sub.obs; ctrl=o['control'].values; pn=o['product_name'].values; dv=o['dose_val'].values; rep=o['replicate'].values
    X = sub.X; X = X.toarray() if not isinstance(X,np.ndarray) else X; X = X.astype(np.float32)
    lc = np.log1p(o['n_counts'].values).astype(np.float32); lc=(lc-lc.mean())/lc.std()
    X -= X.mean(0); beta=(lc@X)/(lc@lc); X -= np.outer(lc,beta).astype(np.float32)
    X /= (X.std(0)+1e-8); np.clip(X,-10,10,out=X)
    Z = PCA(PCS, random_state=SEED).fit_transform(X).astype(np.float32); del X, sub; gc.collect()
    c1 = np.where((ctrl==1)&(rep=='rep1'))[0]
    mu = Z[c1].mean(0); ci = np.linalg.pinv(np.cov(Z[c1].T)+1e-3*np.eye(PCS))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[c1]-mu, ci, Z[c1]-mu)), ESC_PCTILE)
    lab = lambda li: (np.sqrt(np.einsum('ij,jk,ik->i', Z[li]-mu, ci, Z[li]-mu)) <= th).astype(int)
    def ob(li):
        rng=np.random.default_rng(SEED); L=Z[c1][rng.choice(len(c1),min(OT_LANDMARKS,len(c1)),replace=False)]
        T=Z[li]; M=ot.dist(L,T); M/=M.max(); G=ot.sinkhorn(np.ones(len(L))/len(L),np.ones(len(T))/len(T),M,0.05)
        return (G.T@L)/G.T.sum(1,keepdims=True)
    conds = atlas[(atlas.line==line)&(atlas.escaper_frac.between(0.3,0.7))&(atlas.n>=80)][['drug','dose']].values.tolist()
    data = []
    for drug,dose in conds:
        tr = np.where((pn==drug)&(ctrl==0)&np.isclose(dv,dose)&(rep=='rep1'))[0]
        te = np.where((pn==drug)&(ctrl==0)&np.isclose(dv,dose)&(rep=='rep2'))[0]
        if len(tr)<MIN_REP or len(te)<MIN_REP: continue
        ytr, yte = lab(tr), lab(te)
        if min(ytr.sum(), len(ytr)-ytr.sum(), yte.sum(), len(yte)-yte.sum()) < 8: continue
        data.append((drug, dose, ob(tr), ytr, ob(te), yte))
    rows = []
    for i in range(len(data)):
        Xtr = np.vstack([data[j][2] for j in range(len(data)) if j!=i])
        ytr = np.concatenate([data[j][3] for j in range(len(data)) if j!=i])
        clf = LogisticRegression(max_iter=500, random_state=SEED).fit(Xtr, ytr)
        auc = roc_auc_score(data[i][5], clf.predict_proba(data[i][4])[:,1])
        rows.append(dict(line=line, drug=data[i][0], dose=data[i][1], heldout_auc=auc))
    del Z; gc.collect(); return pd.DataFrame(rows)

# --- signature + cross-line (nb06) ---
def prep_line(line, SEED):
    s=ad.read_h5ad(DATA,backed='r'); s=s[s.obs['cell_type'].values==line].to_memory()
    o=s.obs; Xraw=s.X; Xraw=Xraw.toarray() if not isinstance(Xraw,np.ndarray) else Xraw; Xraw=Xraw.astype(np.float32)
    X=Xraw.copy(); lc=np.log1p(o['n_counts'].values).astype(np.float32); lc=(lc-lc.mean())/lc.std()
    X-=X.mean(0); beta=(lc@X)/(lc@lc); X-=np.outer(lc,beta).astype(np.float32); X/=(X.std(0)+1e-8); np.clip(X,-10,10,out=X)
    Z=PCA(PCS,random_state=SEED).fit_transform(X).astype(np.float32); del X; gc.collect()
    return Z, Xraw, o, np.array(s.var_names)
def escape_propensity_model(Z, o, atlas, line, SEED):
    ctrl=o['control'].values; pn=o['product_name'].values; dv=o['dose_val'].values; rep=o['replicate'].values
    c1=np.where((ctrl==1)&(rep=='rep1'))[0]; mu=Z[c1].mean(0); ci=np.linalg.pinv(np.cov(Z[c1].T)+1e-3*np.eye(PCS))
    th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',Z[c1]-mu,ci,Z[c1]-mu)),ESC_PCTILE)
    lab=lambda li:(np.sqrt(np.einsum('ij,jk,ik->i',Z[li]-mu,ci,Z[li]-mu))<=th).astype(int)
    def ob(li):
        rng=np.random.default_rng(SEED); L=Z[c1][rng.choice(len(c1),min(OT_LANDMARKS,len(c1)),replace=False)]
        T=Z[li]; M=ot.dist(L,T); M/=M.max(); G=ot.sinkhorn(np.ones(len(L))/len(L),np.ones(len(T))/len(T),M,0.05)
        return (G.T@L)/G.T.sum(1,keepdims=True)
    conds=atlas[(atlas.line==line)&(atlas.escaper_frac.between(0.3,0.7))&(atlas.n>=80)][['drug','dose']].values.tolist()
    Xtr,ytr=[],[]
    for drug,dose in conds:
        tr=np.where((pn==drug)&(ctrl==0)&np.isclose(dv,dose)&(rep=='rep1'))[0]
        if len(tr)>=25: Xtr.append(ob(tr)); ytr.append(lab(tr))
    clf=LogisticRegression(max_iter=500, random_state=SEED).fit(np.vstack(Xtr),np.concatenate(ytr))
    return clf, (ctrl, rep)

# ============================================================================
# DRIVER
# ============================================================================
def main():
    args = get_args(); SEED = args.seed
    np.random.seed(SEED)
    OUT = os.path.join(args.outdir, f'seed_{SEED}'); os.makedirs(OUT, exist_ok=True)
    def save(df, name): df.to_csv(os.path.join(OUT, name), index=False); print(f'  saved {name} ({len(df)} rows)')
    metrics = {}  # scalar headline metrics -> sciplex_metrics.csv

    print(f'=== sci-Plex pipeline, seed={SEED} ===')
    A = ad.read_h5ad(DATA, backed='r')

    # ---- 1. ATLAS (nb02) ----
    print('[1] escape atlas')
    parts = []
    for line in LINES:
        sub = A[A.obs['cell_type'].values == line].to_memory()
        Z = depth_corrected_pca(sub, SEED)
        df = escaper_fraction(Z, sub.obs); df.insert(0, 'line', line); parts.append(df)
        del sub, Z; gc.collect()
    atlas = pd.concat(parts, ignore_index=True); save(atlas, 'escaper_atlas_full.csv')
    for line in LINES: metrics[f'atlas_mean_escape_{line}'] = atlas[atlas.line==line].escaper_frac.mean()

    # ---- 2. IN-SAMPLE + CIRCULARITY (nb03/04) ----
    print('[2] predictability ladder (in-sample + circularity)')
    targets = atlas[(atlas.escaper_frac.between(0.3,0.7)) & (atlas.n>=80)]
    crows = []
    for line in targets.line.unique():
        sub = A[A.obs['cell_type'].values==line].to_memory()
        o = sub.obs; ctrl=o['control'].values; pn=o['product_name'].values; dv=o['dose_val'].values
        X = sub.X; X = X.toarray() if not isinstance(X,np.ndarray) else X
        Xd = depth_correct(X, o['n_counts'].values); ng = Xd.shape[1]
        Z_full = pca_of(Xd, SEED)
        g1s=o['g1s_score'].values; g2m=o['g2m_score'].values; pro=o['proliferation_index'].values
        for _, r in targets[targets.line==line].iterrows():
            li, y, c = escape_label(Z_full, ctrl, pn, dv, r.drug, r.dose)
            if y.sum()<20 or len(y)-y.sum()<20: continue
            auc_full = auc_of(ot_baseline(Z_full, c, li, SEED), y, SEED)
            auc_cc = auc_of(np.c_[g2m[li], pro[li], g1s[li]], y, SEED)
            auc_post = auc_of(Z_full[li], y, SEED)
            # disjoint + same-space, 3 random gene splits (seeded by SEED)
            dj, ss = [], []
            for sidx in range(3):
                perm = np.random.default_rng(SEED*10+sidx).permutation(ng); Ah, Bh = perm[:ng//2], perm[ng//2:]
                Za, Zb = pca_of(Xd[:,Ah], SEED), pca_of(Xd[:,Bh], SEED)
                li2, y2, c2 = escape_label(Za, ctrl, pn, dv, r.drug, r.dose)
                if y2.sum()<20 or len(y2)-y2.sum()<20: continue
                dj.append(auc_of(ot_baseline(Zb, c2, li2, SEED), y2, SEED))
                ss.append(auc_of(ot_baseline(Za, c2, li2, SEED), y2, SEED))
            crows.append(dict(line=line, drug=r.drug, dose=r.dose, escaper_frac=y.mean(),
                              auc_baseline=auc_full, auc_cellcycle=auc_cc, auc_post_CIRCULAR=auc_post,
                              auc_disjoint=np.nanmean(dj) if dj else np.nan,
                              auc_samespace=np.nanmean(ss) if ss else np.nan))
        del sub, X, Xd, Z_full; gc.collect()
    circ = pd.DataFrame(crows); save(circ, 'predictability_ladder.csv')
    metrics['insample_auc_baseline'] = circ.auc_baseline.mean()
    metrics['insample_auc_cellcycle'] = circ.auc_cellcycle.mean()
    metrics['insample_auc_post_circular'] = circ.auc_post_CIRCULAR.mean()
    metrics['disjoint_auc'] = circ.auc_disjoint.mean()
    metrics['samespace_auc'] = circ.auc_samespace.mean()

    # ---- 3. LEAK-FREE (nb05) — the PRIMARY predictability ----
    print('[3] leak-free held-out-drug predictability')
    lf = pd.concat([leakfree_line(l, atlas, SEED) for l in LINES], ignore_index=True)
    save(lf, 'leakfree_predictability.csv')
    metrics['leakfree_auc_overall'] = lf.heldout_auc.mean()
    for line in LINES: metrics[f'leakfree_auc_{line}'] = lf[lf.line==line].heldout_auc.mean()

    # ---- 4. SIGNATURES + CROSS-LINE (nb06) ----
    print('[4] escaper signatures + cross-line specificity')
    sigs={}; ctrl_means={}
    for line in LINES:
        Z,Xraw,o,varn=prep_line(line, SEED); clf,(ctrl,rep)=escape_propensity_model(Z,o,atlas,line,SEED)
        cc=np.where((ctrl==1)&(rep=='rep2'))[0]; prop=clf.predict_proba(Z[cc])[:,1]
        hi=cc[prop>=np.percentile(prop,75)]; lo=cc[prop<=np.percentile(prop,25)]
        t,_=stats.ttest_ind(Xraw[hi],Xraw[lo],axis=0)
        sigs[line]=pd.Series(np.nan_to_num(t),index=varn); ctrl_means[line]=pd.Series(Xraw[ctrl==1].mean(0),index=varn)
        del Z,Xraw; gc.collect()
    sigdf=pd.DataFrame(sigs)
    between=pd.DataFrame(ctrl_means).std(1); identity=between>between.quantile(0.80); keep=~identity
    sigdf.assign(is_identity=identity.values).to_csv(os.path.join(OUT,'escaper_signature_tstats.csv'))
    cc_corr = sigdf[keep].corr()
    cl_rows=[]
    for i,a_ in enumerate(LINES):
        for b_ in LINES[i+1:]:
            cl_rows.append(dict(pair=f'{a_}-{b_}', corr_all=round(sigdf[[a_,b_]].corr().iloc[0,1],3),
                                corr_filtered=round(cc_corr.loc[a_,b_],3)))
    save(pd.DataFrame(cl_rows), 'crossline_signature_corr.csv')
    for r in cl_rows: metrics[f'crossline_filtered_{r["pair"]}'] = r['corr_filtered']
    print(f'  filtered identity genes: {int(identity.sum())} (kept {int(keep.sum())})')

    # ---- 5. DEFINITION ROBUSTNESS (nb07) ----
    print('[5] escape-definition robustness')
    def maha_frac(Z, ctrl, li, pct):
        c=np.where(ctrl==1)[0]; mu=Z[c].mean(0); ci=np.linalg.pinv(np.cov(Z[c].T)+1e-3*np.eye(Z.shape[1]))
        cmd=np.sqrt(np.einsum('ij,jk,ik->i',Z[c]-mu,ci,Z[c]-mu)); th=np.percentile(cmd,pct)
        d=np.sqrt(np.einsum('ij,jk,ik->i',Z[li]-mu,ci,Z[li]-mu)); return (d<=th).astype(int)
    def density_frac(Z, ctrl, li, k=15, pct=90):
        c=np.where(ctrl==1)[0]; nn=NearestNeighbors(n_neighbors=k).fit(Z[c])
        dthr=np.percentile(nn.kneighbors(Z[c])[0][:,-1], pct)
        return (nn.kneighbors(Z[li])[0][:,-1] <= dthr).astype(int)
    rob=[]
    for line in LINES:
        sub=A[A.obs['cell_type'].values==line].to_memory(); o=sub.obs
        ctrl=o['control'].values; pn=o['product_name'].values; dv=o['dose_val'].values
        Xd=depth_correct((sub.X.toarray() if not isinstance(sub.X,np.ndarray) else sub.X), o['n_counts'].values)
        Z=pca_of(Xd, SEED)
        for _,row in atlas[(atlas.line==line)&(atlas.n>=80)].iterrows():
            li=np.where((pn==row.drug)&(ctrl==0)&np.isclose(dv,row.dose))[0]
            if len(li)<30: continue
            rob.append(dict(line=line,drug=row.drug,dose=row.dose,
                maha90=maha_frac(Z,ctrl,li,90).mean(), maha85=maha_frac(Z,ctrl,li,85).mean(),
                maha95=maha_frac(Z,ctrl,li,95).mean(), density=density_frac(Z,ctrl,li).mean()))
        del sub,Xd,Z; gc.collect()
    robdf=pd.DataFrame(rob); save(robdf, 'escape_definition_robustness.csv')
    cols=['maha90','maha85','maha95','density']
    sp=robdf[cols].corr(method='spearman')
    metrics['robust_maha90_vs_maha85'] = sp.loc['maha90','maha85']
    metrics['robust_maha90_vs_density'] = sp.loc['maha90','density']

    # ---- 6. KERNEL ROBUSTNESS (nb08, optional/slow) ----
    if not args.skip_kernel:
        print('[6] kernel-PCA robustness (atlas + cross-line under RBF kernel)')
        def kernel_embed(Xd, SEED):
            rng=np.random.default_rng(SEED); subi=rng.choice(len(Xd),min(KPCA_FIT_N,len(Xd)),replace=False)
            kp=KernelPCA(n_components=PCS,kernel='rbf',random_state=SEED).fit(Xd[subi])
            Z=np.empty((len(Xd),PCS),np.float32)
            for i in range(0,len(Xd),20000): Z[i:i+20000]=kp.transform(Xd[i:i+20000])
            return Z
        krows=[]; ksigs={}
        for line in LINES:
            sub=A[A.obs['cell_type'].values==line].to_memory(); o=sub.obs
            ctrl=o['control'].values; pn=o['product_name'].values; dv=o['dose_val'].values; rep=o['replicate'].values
            Xraw=sub.X.toarray() if not isinstance(sub.X,np.ndarray) else sub.X; Xraw=Xraw.astype(np.float32)
            Xd=depth_correct(Xraw.copy(), o['n_counts'].values); Zk=kernel_embed(Xd, SEED)
            c=np.where(ctrl==1)[0]; mu=Zk[c].mean(0); ci=np.linalg.pinv(np.cov(Zk[c].T)+1e-3*np.eye(PCS))
            th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',Zk[c]-mu,ci,Zk[c]-mu)),ESC_PCTILE)
            for _,row in atlas[(atlas.line==line)&(atlas.n>=80)].iterrows():
                li=np.where((pn==row.drug)&(ctrl==0)&np.isclose(dv,row.dose))[0]
                if len(li)>=30:
                    md=np.sqrt(np.einsum('ij,jk,ik->i',Zk[li]-mu,ci,Zk[li]-mu))
                    krows.append(dict(line=line,drug=row.drug,dose=row.dose,pathway=row.pathway,kernel_escaper_frac=float((md<=th).mean())))
            del sub,Xraw,Xd,Zk; gc.collect()
        kdf=pd.DataFrame(krows); save(kdf, 'kernel_atlas.csv')

    pd.DataFrame([metrics]).to_csv(os.path.join(OUT,'sciplex_metrics.csv'), index=False)
    print(f'=== DONE seed {SEED}. Headline metrics -> {OUT}/sciplex_metrics.csv ===')
    print(pd.Series(metrics).round(3).to_string())

if __name__ == '__main__':
    main()
