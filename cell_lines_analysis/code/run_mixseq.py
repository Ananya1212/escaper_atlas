#!/usr/bin/env python
"""
run_mixseq.py — end-to-end MIX-Seq escaper validation + checks, seeded.

    python run_mixseq.py --seed 0   ... (0..4)

Reproduces every MIX-Seq metric in the manuscript: full-panel escape atlas, nutlin/TP53
p53-target correlation, escape-vs-sensitivity (variance-filtered), and the four metric
checks (downsampling stability, QC covariates, response magnitude). Code is copied
verbatim from notebooks 10 and 11; the only change is random_state=0/default_rng(0) ->
the --seed value. Requires the mixseq/ folder of experiment zips and
results/mixseq_sensitivity.csv (from export_mixseq_viability.R).

NOTE on what varies with seed: MIX-Seq escape uses PCA(random_state=SEED) and HVG
selection; the downsampling check uses default_rng(SEED). Most MIX-Seq atlas numbers are
near-deterministic; report SE only where they vary (see aggregate_seeds.py / collaborator
guidance: single value for atlas/rankings/nutlin-rho, SE for quantities that move).
"""
import argparse, os, gc, zipfile
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.io, ot
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

MIX = os.environ.get('MIXSEQ_DIR', '../mixseq/')
SENS_CSV = os.environ.get('MIXSEQ_SENS', 'results/mixseq_sensitivity.csv')
WORK = '/tmp/mixseq_unzip/'
PCS = 25; ESC_PCTILE = 90; MIN_CELLS = 20; OT_LANDMARKS = 800
P53 = ['CDKN1A','MDM2','GDF15','FDXR','BAX','BTG2','TP53I3','RRM2B']

# (treated folder, drug label, matching DMSO, .rds comparison name) — same-batch/chemistry pairing
PANEL = [('Idasanutlin_24hr_expt1','Nutlin','DMSO_24hr_expt1','Idasanutlin_24hr_expt1'),
         ('Bortezomib_24hr_expt1','Bortezomib','DMSO_24hr_expt1','Bortezomib_24hr_expt1'),
         ('Trametinib_24hr_expt1','Trametinib_e1','DMSO_24hr_expt1','Trametinib_24hr_expt1'),
         ('BRD3379_24hr_expt3','BRD3379','DMSO_24hr_expt3','BRD3379_24hr_expt3'),
         ('Dabrafenib_24hr_expt3','Dabrafenib','DMSO_24hr_expt3','Dabrafenib_24hr_expt3'),
         ('Navitoclax_24hr_expt3','Navitoclax','DMSO_24hr_expt3','Navitoclax_24hr_expt3'),
         ('Trametinib_24hr_expt3','Trametinib_e3','DMSO_24hr_expt3','Trametinib_24hr_expt3'),
         ('Everolimus_expt10','Everolimus','DMSO_expt10','Everolimus_expt10'),
         ('Afatinib_expt10','Afatinib','DMSO_expt10','Afatinib_expt10'),
         ('Taselisib_expt10','Taselisib','DMSO_expt10','Taselisib_expt10'),
         ('AZD5591_expt10','AZD5591','DMSO_expt10','AZD5591_expt10'),
         ('JQ1_expt10','JQ1','DMSO_expt10','JQ1_expt10'),
         ('Gemcitabine_expt10','Gemcitabine','DMSO_expt10','Gemcitabine_expt10'),
         ('Trametinib_expt10','Trametinib_e10','DMSO_expt10','Trametinib_expt10'),
         ('Prexasertib_expt10','Prexasertib','DMSO_expt10','Prexasertib_expt10')]

def ensure(folder):
    if not os.path.isdir(WORK+folder):
        with zipfile.ZipFile(MIX+folder+'.zip') as z: z.extractall(WORK)
def load_expt(folder):
    ensure(folder); b=WORK+folder
    M=scipy.io.mmread(f'{b}/matrix.mtx').tocsr().T
    g=pd.read_csv(f'{b}/genes.tsv',sep='\t',header=None); bc=pd.read_csv(f'{b}/barcodes.tsv',sep='\t',header=None)[0].values
    cls=pd.read_csv(f'{b}/classifications.csv').set_index('barcode')
    a=ad.AnnData(M); a.var_names=g[1].values; a.var_names_make_unique(); a.obs_names=bc
    a.obs=cls.reindex(a.obs_names); return a[a.obs['cell_quality']=='normal'].copy()
def norm(s): return ''.join(ch for ch in str(s).upper() if ch.isalnum())

def escape_table(treated, drug, dmso, SEED, cap=None, score_p53=False):
    """nb10/nb11 core: per-(line) escape + response magnitude + covariates, seeded."""
    t=load_expt(treated); t.obs['cond']='treat'; d=load_expt(dmso); d.obs['cond']='DMSO'
    a=ad.concat([t,d]); a.obs_names_make_unique()
    a.obs['n_counts']=np.asarray(a.X.sum(1)).ravel()
    sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
    if score_p53:
        p53=[g for g in P53 if g in a.var_names]; sc.tl.score_genes(a,p53,score_name='p53')
    sc.pp.highly_variable_genes(a,n_top_genes=2000); aH=a[:,a.var.highly_variable].copy()
    Z=PCA(25,random_state=SEED).fit_transform(sc.pp.scale(aH,max_value=10,copy=True).X)
    rng=np.random.default_rng(SEED); rows=[]
    for line in a.obs['singlet_ID'].dropna().unique():
        mk=(a.obs['singlet_ID']==line).values
        ci=np.where(mk&(a.obs['cond']=='DMSO').values)[0]; ti_all=np.where(mk&(a.obs['cond']=='treat').values)[0]
        if len(ci)<MIN_CELLS or len(ti_all)<MIN_CELLS: continue
        ti=rng.choice(ti_all,cap,replace=False) if (cap and len(ti_all)>cap) else ti_all
        mu=Z[ci].mean(0); cinv=np.linalg.pinv(np.cov(Z[ci].T)+1e-3*np.eye(25))
        dtr=np.sqrt(np.einsum('ij,jk,ik->i',Z[ti]-mu,cinv,Z[ti]-mu))
        th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',Z[ci]-mu,cinv,Z[ci]-mu)),ESC_PCTILE)
        o=a.obs; r=dict(drug=drug,line=line.split('_')[0],line_full=line,escaper_frac=float((dtr<=th).mean()),
            response_magnitude=float(dtr.mean()),n_trt=len(ti_all),n_ctrl=len(ci),
            pct_mito=float(o['percent.mito'].values[ti_all].mean()),
            cell_det_rate=float(o['cell_det_rate'].values[ti_all].mean()),
            n_counts=float(o['n_counts'].values[ti_all].mean()),
            singlet_dev=float(o['singlet_dev'].values[ti_all].mean()) if 'singlet_dev' in o else np.nan)
        if score_p53: r['p53_induction']=float(o['p53'].values[ti_all].mean()-o['p53'].values[ci].mean())
        rows.append(r)
    del t,d,a,aH,Z; gc.collect(); return pd.DataFrame(rows)

# --- Cross-platform predictability (nb12: control-split + leave-one-drug-out, seeded) ---
def embed_experiment(treated, dmso, SEED):
    """Joint PCA of treated+control for one experiment; returns Z, obs."""
    t=load_expt(treated); t.obs['cond']='treat'; d=load_expt(dmso); d.obs['cond']='DMSO'
    a=ad.concat([t,d]); a.obs_names_make_unique()
    sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a); sc.pp.highly_variable_genes(a,n_top_genes=2000)
    aH=a[:,a.var.highly_variable].copy()
    Z=PCA(PCS,random_state=SEED).fit_transform(sc.pp.scale(aH,max_value=10,copy=True).X).astype(np.float32)
    del t,d,aH; gc.collect(); return Z, a.obs

def ot_baseline(Z, ctrl_ref_idx, li, SEED, reg=0.05):
    rng=np.random.default_rng(SEED); L=Z[ctrl_ref_idx][rng.choice(len(ctrl_ref_idx),min(OT_LANDMARKS,len(ctrl_ref_idx)),replace=False)]
    T=Z[li]; M=ot.dist(L,T); M/=M.max(); G=ot.sinkhorn(np.ones(len(L))/len(L),np.ones(len(T))/len(T),M,reg)
    return (G.T@L)/G.T.sum(1,keepdims=True)

def predictability_one_seed(SEED):
    """Control-split + leave-one-drug-out predictability, per seed.
       For each (line,drug) intermediate condition: define escape geometry on control-half-A,
       OT-baseline matched to control-half-B; pool across conditions; leave-one-drug-out classify."""
    data=[]   # (cid, drug, baseline_features, escape_labels)
    for treated,drug,dmso,_comp in PANEL:
        Z,obs=embed_experiment(treated,dmso,SEED)
        sid=obs['singlet_ID'].values; cond=obs['cond'].values
        rng=np.random.default_rng(SEED)
        for line in pd.unique(sid[~pd.isna(sid)]):
            mk=(sid==line)
            ctrl=np.where(mk&(cond=='DMSO'))[0]; trt=np.where(mk&(cond=='treat'))[0]
            if len(ctrl)<30 or len(trt)<80: continue
            perm=rng.permutation(ctrl); cA=perm[:len(ctrl)//2]; cB=perm[len(ctrl)//2:]
            mu=Z[cA].mean(0); ci=np.linalg.pinv(np.cov(Z[cA].T)+1e-3*np.eye(PCS))
            th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',Z[cA]-mu,ci,Z[cA]-mu)),ESC_PCTILE)
            md=np.sqrt(np.einsum('ij,jk,ik->i',Z[trt]-mu,ci,Z[trt]-mu)); y=(md<=th).astype(int)
            if y.mean()<0.3 or y.mean()>0.7: continue
            if y.sum()<20 or len(y)-y.sum()<20: continue
            base=ot_baseline(Z, cB, trt, SEED)
            data.append((f'{drug}|{line}', drug, base, y))
        del Z; gc.collect()
    rows=[]
    for i,(cid,drug,Xte,yte) in enumerate(data):
        tr=[j for j in range(len(data)) if data[j][1]!=drug]
        if not tr: continue
        Xtr=np.vstack([data[j][2] for j in tr]); ytr=np.concatenate([data[j][3] for j in tr])
        if ytr.sum()<10 or len(ytr)-ytr.sum()<10: continue
        clf=LogisticRegression(max_iter=500,random_state=SEED).fit(Xtr,ytr)
        try: auc=roc_auc_score(yte,clf.predict_proba(Xte)[:,1])
        except: continue
        rows.append(dict(seed=SEED,condition=cid,drug=drug,n=len(yte),escaper_frac=yte.mean(),heldout_auc=auc))
    return pd.DataFrame(rows)

def heldout_pool_trametinib(SEED):
    pools=[('Trametinib_24hr_expt1','DMSO_24hr_expt1','e1'),
           ('Trametinib_24hr_expt3','DMSO_24hr_expt3','e3'),
           ('Trametinib_expt10','DMSO_expt10','e10')]
    rows=[]; poolsets={}
    for tr,dm,tag in pools:
        Z,obs=embed_experiment(tr,dm,SEED); sid=obs['singlet_ID'].values; cond=obs['cond'].values
        rng=np.random.default_rng(SEED); ds=[]
        for line in pd.unique(sid[~pd.isna(sid)]):
            mk=(sid==line); ctrl=np.where(mk&(cond=='DMSO'))[0]; trt=np.where(mk&(cond=='treat'))[0]
            if len(ctrl)<30 or len(trt)<60: continue
            perm=rng.permutation(ctrl); cA=perm[:len(ctrl)//2]; cB=perm[len(ctrl)//2:]
            mu=Z[cA].mean(0); ci=np.linalg.pinv(np.cov(Z[cA].T)+1e-3*np.eye(PCS))
            th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',Z[cA]-mu,ci,Z[cA]-mu)),ESC_PCTILE)
            y=(np.sqrt(np.einsum('ij,jk,ik->i',Z[trt]-mu,ci,Z[trt]-mu))<=th).astype(int)
            if y.sum()<10 or len(y)-y.sum()<10: continue
            ds.append((ot_baseline(Z,cB,trt,SEED), y))
        if ds: poolsets[tag]=(np.vstack([d[0] for d in ds]), np.concatenate([d[1] for d in ds]))
        del Z; gc.collect()
    tags=list(poolsets)
    for train_tag in tags:
        Xtr,ytr=poolsets[train_tag]
        if ytr.sum()<10 or len(ytr)-ytr.sum()<10: continue
        clf=LogisticRegression(max_iter=500,random_state=SEED).fit(Xtr,ytr)
        for test_tag in tags:
            if test_tag==train_tag: continue
            Xte,yte=poolsets[test_tag]
            if yte.sum()<5 or len(yte)-yte.sum()<5: continue
            try: rows.append(dict(seed=SEED,train_pool=train_tag,test_pool=test_tag,n=len(yte),auc=roc_auc_score(yte,clf.predict_proba(Xte)[:,1])))
            except: pass
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--outdir',default='results')
    args=ap.parse_args(); SEED=args.seed; np.random.seed(SEED)
    OUT=os.path.join(args.outdir,f'seed_{SEED}'); os.makedirs(OUT,exist_ok=True)
    def save(df,name): df.to_csv(os.path.join(OUT,name),index=False); print(f'  saved {name} ({len(df)})')
    metrics={}

    print(f'=== MIX-Seq pipeline, seed={SEED} ===')
    # ---- atlas across panel (nb10) ----
    atlas=[]
    for t,d,dm,comp in PANEL:
        df=escape_table(t,d,dm,SEED); atlas.append(df)
        print(f'  {d:16s}: {len(df):3d} lines | mean escape {df.escaper_frac.mean():.3f}')
    atlas=pd.concat(atlas,ignore_index=True); save(atlas,'mixseq_escape_atlas.csv')

    # ---- nutlin p53 (nb10/11) ----
    nut=escape_table('Idasanutlin_24hr_expt1','Nutlin','DMSO_24hr_expt1',SEED,score_p53=True)
    rho1,p1=spearmanr(nut.escaper_frac,nut.p53_induction); save(nut,'mixseq_nutlin_p53.csv')
    metrics['nutlin_p53_rho']=round(rho1,3); print(f'  nutlin escape vs p53: rho {rho1:.3f} p {p1:.1e}')

    # ---- escape vs sensitivity, variance-filtered (nb10/11) ----
    sens=pd.read_csv(SENS_CSV)
    rows=[]
    for t,d,dm,comp in PANEL:
        s=sens[sens.comparison==comp].copy(); s['key']=s['cell_line'].map(norm)
        g=atlas[atlas.drug==d].copy(); g['key']=g['line_full'].map(norm)
        m=g.merge(s[['key','sens']],on='key').dropna(subset=['sens','escaper_frac'])
        if len(m)>=8:
            rows.append(dict(drug=d,n_lines=len(m),rho_escape_vs_sens=spearmanr(m.escaper_frac,m.sens)[0],
                             escape_std=atlas[atlas.drug==d].escaper_frac.std()))
    sdf=pd.DataFrame(rows); save(sdf,'mixseq_escape_vs_sensitivity.csv')
    for thr in [0.05,0.10,0.15]:
        f=sdf[sdf.escape_std>=thr]
        if len(f):
            metrics[f'sens_pctneg_std{thr}']=round(100*(f.rho_escape_vs_sens<0).mean(),1)
            metrics[f'sens_meanrho_std{thr}']=round(f.rho_escape_vs_sens.mean(),3)

    # ---- downsampling stability (nb11) ----
    dsr=[]
    for t,d,dm,comp in PANEL[:8]:
        full=atlas[atlas.drug==d].set_index('line').escaper_frac
        ds=escape_table(t,d,dm,SEED,cap=40).set_index('line').escaper_frac
        j=pd.concat([full,ds],axis=1,keys=['full','ds40']).dropna()
        if len(j)>=8: dsr.append(dict(drug=d,n=len(j),corr_full_vs_downsampled=round(spearmanr(j.full,j.ds40)[0],3)))
    dsdf=pd.DataFrame(dsr); save(dsdf,'mixseq_downsample_stability.csv')
    if len(dsdf): metrics['downsample_mean_corr']=round(dsdf.corr_full_vs_downsampled.mean(),3)

    # ---- QC covariates + response magnitude (nb11) ----
    cov=atlas  # atlas already carries covariates from escape_table
    qrows=[]
    for c in ['n_trt','n_ctrl','pct_mito','cell_det_rate','n_counts','singlet_dev']:
        rs=[spearmanr(g.escaper_frac,g[c])[0] for _,g in cov.groupby('drug') if g[c].notna().sum()>=8 and g[c].std()>0]
        qrows.append(dict(covariate=c,mean_rho=round(np.nanmean(rs),3),n_drugs=len(rs)))
    save(pd.DataFrame(qrows),'mixseq_qc_confounds.csv')
    rmr=[]
    for d,g in cov.groupby('drug'):
        if len(g)>=8: rmr.append(dict(drug=d,n=len(g),rho_escape_vs_respmag=round(spearmanr(g.escaper_frac,g.response_magnitude)[0],3)))
    rmdf=pd.DataFrame(rmr)
    # opposite-sign comparison: escape<->sensitivity vs response-magnitude<->sensitivity (per drug, sensitivity-joined)
    osr=[]
    for t,d,dm,comp in PANEL:
        s=sens[sens.comparison==comp].copy(); s['key']=s['cell_line'].map(norm)
        g=cov[cov.drug==d].copy(); g['key']=g['line_full'].map(norm)
        mm=g.merge(s[['key','sens']],on='key').dropna(subset=['sens','escaper_frac','response_magnitude'])
        if len(mm)>=8:
            osr.append(dict(drug=d,n=len(mm),
                rho_escape_sens=round(spearmanr(mm.escaper_frac,mm.sens)[0],3),
                rho_respmag_sens=round(spearmanr(mm.response_magnitude,mm.sens)[0],3)))
    osdf=pd.DataFrame(osr, columns=['drug','n','rho_escape_sens','rho_respmag_sens'])
    out_rm = rmdf.merge(osdf,on='drug',how='outer') if (len(rmdf) and len(osdf)) else (rmdf if len(rmdf) else osdf)
    save(out_rm,'mixseq_respmag_vs_escape.csv')
    if len(rmdf): metrics['escape_vs_respmag_mean']=round(rmdf.rho_escape_vs_respmag.mean(),3)
    if len(osdf):
        metrics['escape_sens_mean']=round(osdf.rho_escape_sens.mean(),3)
        metrics['respmag_sens_mean']=round(osdf.rho_respmag_sens.mean(),3)
        # fraction of drugs where the two have opposite sign (the key claim)
        opp=((osdf.rho_escape_sens<0)&(osdf.rho_respmag_sens>0)).mean()
        metrics['opposite_sign_frac']=round(float(opp),3)

    # --- cross-platform predictability (nb12): this seed only; aggregate_seeds combines seeds ---
    pred=predictability_one_seed(SEED); save(pred,'mixseq_predictability_perseed.csv')
    if len(pred):
        metrics['predictability_auc']=round(float(pred.heldout_auc.mean()),4)
        metrics['predictability_frac_above_chance']=round(float((pred.heldout_auc>0.5).mean()),3)
    hop=heldout_pool_trametinib(SEED); save(hop,'mixseq_heldout_pool_trametinib.csv')
    if len(hop): metrics['heldout_pool_auc']=round(float(hop.auc.mean()),4)

    pd.DataFrame([metrics]).to_csv(os.path.join(OUT,'mixseq_metrics.csv'),index=False)
    print(f'=== DONE seed {SEED}. -> {OUT}/mixseq_metrics.csv ==='); print(pd.Series(metrics).to_string())

if __name__=='__main__': main()
