#!/n/groups/patel/adithya/acenv/bin/python
"""Per-drug stats for ALL 67 MPs, each dataset (from saved per-cell MP scores, backed mode).
For each (MP, drug at top dose vs vehicle): signed Cohen's d (saved residual table) + Mann-Whitney
p (fast normal-approx via searchsorted) + BH-FDR within MP. Saves allMP_perdrug_stats.csv per dataset.
"""
import anndata as ad, pandas as pd, numpy as np
from scipy.stats import mannwhitneyu, norm
from collections import defaultdict

VD="/n/scratch/users/a/adm808/cancer_atlas/validation_data"
RES="/n/scratch/users/a/adm808/cancer_atlas/results/A549"
MP_CSV="/n/scratch/users/a/adm808/cancer_atlas/3CA/Supplemental/43018_2025_957_MOESM4_ESM.csv"
mpcols=list(pd.read_csv(MP_CSV).columns)
CFG={"sciplex":dict(h5=f"{VD}/sciplex3/A549/adata_A549_normalized.h5ad",drug="product_name",control="Vehicle",dose="dose",top=10000.0),
     "tahoe":  dict(h5=f"{VD}/tahoe/A549/adata_A549_normalized.h5ad",drug="drug",control="DMSO_TF",dose="conc",top=5.0)}

def bh_fdr(p):
    p=np.asarray(p,float);n=len(p)
    if n==0: return p
    o=np.argsort(p);r=np.arange(1,n+1);q=np.minimum.accumulate((p[o]*n/r)[::-1])[::-1]
    out=np.empty(n);out[o]=np.clip(q,0,1);return out

def mwu_p_fast(x, sorted_v, n2):
    """two-sided MWU p (normal approx, continuous data) of x vs vehicle (sorted)."""
    n1=x.size
    lt=np.searchsorted(sorted_v,x,side='left'); le=np.searchsorted(sorted_v,x,side='right')
    U=(lt+(le-lt)*0.5).sum()
    mu=n1*n2/2.0; sig=np.sqrt(n1*n2*(n1+n2+1)/12.0)
    z=(U-mu)/sig
    return 2*norm.sf(abs(z))

for name,c in CFG.items():
    A=ad.read_h5ad(c["h5"],backed="r"); obs=A.obs
    cohend=pd.read_csv(f"{RES}/{name}/drugMP_cohend.csv",index_col=0)
    drugs=obs[c["drug"]].astype(str).to_numpy()
    veh_pos=np.where(drugs==c["control"])[0]
    dose=pd.to_numeric(obs[c["dose"]],errors="coerce").to_numpy()
    treated=np.where((dose==c["top"])&(drugs!=c["control"]))[0]
    groups=defaultdict(list)
    for p in treated: groups[drugs[p]].append(p)
    groups={d:np.asarray(v) for d,v in groups.items() if len(v)>=30}
    M=obs[mpcols].to_numpy()                     # cells x 67
    recs=[]
    for j,mp in enumerate(mpcols):
        col=M[:,j]; sv=np.sort(col[veh_pos]); n2=sv.size
        for d,pos in groups.items():
            cd=cohend.at[d,mp] if d in cohend.index else np.nan
            recs.append((mp,d,len(pos),float(cd),mwu_p_fast(col[pos],sv,n2)))
    df=pd.DataFrame(recs,columns=["MP","drug","n_cells","cohen_d","mwu_p"])
    df["bh_fdr"]=df.groupby("MP")["mwu_p"].transform(lambda s: bh_fdr(s.values))
    # validate fast-MWU against scipy on one (MP,drug)
    mp0,d0=mpcols[27],list(groups)[0]; col=M[:,27]
    p_sp=mannwhitneyu(col[groups[d0]],col[veh_pos],alternative="two-sided").pvalue
    p_fast=mwu_p_fast(col[groups[d0]],np.sort(col[veh_pos]),veh_pos.size)
    df.to_csv(f"{RES}/{name}/allMP_perdrug_stats.csv",index=False)
    print(f"[{name}] rows={len(df)} ({df.MP.nunique()} MPs x {df.drug.nunique()} drugs) | "
          f"validate MWU {mp0}/{d0}: scipy {p_sp:.2e} vs fast {p_fast:.2e}")
print("DONE")
