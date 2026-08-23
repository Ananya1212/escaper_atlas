#!/n/groups/patel/adithya/acenv/bin/python
"""All-MP drug screen (generalizes the NRF2 screen to all 67 MPs).
Per dataset, per MP: drug is a HIT if BH-FDR<0.05 AND |Cohen's d| in the top tail (5/10/20%).
Cross-platform replication = drug is a same-direction hit in BOTH datasets.
Also per-MP threshold-free reproducibility = Spearman of signed-d over shared drugs.
Outputs (clearly labelled) -> results/A549/cross_dataset/allMP_screen/.
"""
import pandas as pd, numpy as np, re, os, scipy.stats as ss
RES="/n/scratch/users/a/adm808/cancer_atlas/results/A549"
OUT=f"{RES}/cross_dataset/allMP_screen"; os.makedirs(OUT, exist_ok=True)
DS=["sciplex","tahoe"]; LEVELS=[5,10,20]; FDR=0.05
SALTS=r'\b(hydrochloride|hcl|2hcl|dihydrochloride|sulfate|sodium|free base|maleate|mesylate|phosphate|acetate|citrate|tartaric acid|potassium|calcium|fumarate|succinate|besylate|tosylate|hydrate|dihydrate)\b'
def norm_drug(s):
    s=re.sub(r'\(.*?\)',' ',str(s)); s=re.sub(SALTS,' ',s,flags=re.I); return re.sub(r'[^a-z0-9]','',s.lower())

stats={d: pd.read_csv(f"{RES}/{d}/allMP_perdrug_stats.csv") for d in DS}
for d in DS: stats[d]['ndrug']=stats[d]['drug'].map(norm_drug)
mps=list(stats['sciplex']['MP'].unique())

# ---- per-dataset hit lists (the per-MP drug lists) ----
hit_rows=[]
for d in DS:
    for mp,g in stats[d].groupby('MP'):
        ada=g['cohen_d'].abs().values
        for L in LEVELS:
            thr=np.percentile(ada,100-L)
            h=g[(g['cohen_d'].abs()>=thr)&(g['bh_fdr']<FDR)]
            for _,r in h.iterrows():
                hit_rows.append((d,mp,L,r['drug'],r['ndrug'],round(r['cohen_d'],3),r['bh_fdr'],
                                 'up' if r['cohen_d']>0 else 'down'))
hits=pd.DataFrame(hit_rows,columns=['dataset','MP','tail_pct','drug','ndrug','cohen_d','bh_fdr','direction'])
hits.to_csv(f"{OUT}/hits_by_dataset_long.csv",index=False)

# ---- per-MP replication + reproducibility ----
rep_rows=[]; summ=[]
for mp in mps:
    s=stats['sciplex'][stats['sciplex'].MP==mp].drop_duplicates('ndrug').set_index('ndrug')
    t=stats['tahoe'][stats['tahoe'].MP==mp].drop_duplicates('ndrug').set_index('ndrug')
    shared=s.index.intersection(t.index)
    rho,pv=(ss.spearmanr(s.loc[shared,'cohen_d'],t.loc[shared,'cohen_d']) if len(shared)>=5 else (np.nan,np.nan))
    row={'MP':mp,'n_shared_drugs':len(shared),'spearman_rho':round(rho,3) if rho==rho else np.nan,'spearman_p':pv}
    for L in LEVELS:
        hs=set(hits[(hits.dataset=='sciplex')&(hits.MP==mp)&(hits.tail_pct==L)]['ndrug'])
        ht=set(hits[(hits.dataset=='tahoe')&(hits.MP==mp)&(hits.tail_pct==L)]['ndrug'])
        rep=[]
        for k in hs&ht:
            if k in s.index and k in t.index and np.sign(s.loc[k,'cohen_d'])==np.sign(t.loc[k,'cohen_d']):
                rep.append(k)
                if L==10: rep_rows.append((mp,k,round(s.loc[k,'cohen_d'],3),round(t.loc[k,'cohen_d'],3),
                                           'up' if s.loc[k,'cohen_d']>0 else 'down'))
        row[f'sciplex_n_{L}']=len(hs); row[f'tahoe_n_{L}']=len(ht); row[f'replicated_n_{L}']=len(rep)
    summ.append(row)
rep=pd.DataFrame(rep_rows,columns=['MP','ndrug','sciplex_d','tahoe_d','direction'])
rep.to_csv(f"{OUT}/replicated_drugs_tail10_long.csv",index=False)
ov=pd.DataFrame(summ).sort_values(['replicated_n_10','spearman_rho'],ascending=False)
ov.to_csv(f"{OUT}/perMP_overview.csv",index=False)

print(f"datasets: sciplex {stats['sciplex'].shape}, tahoe {stats['tahoe'].shape} | shared drugs/MP ~ {ov['n_shared_drugs'].median():.0f}")
print(f"\ntotal per-dataset hits (FDR<0.05 & |d| tail): "
      f"sciplex {((hits.dataset=='sciplex')).sum()}, tahoe {((hits.dataset=='tahoe')).sum()} rows across MP x tail")
print("\n=== MPs with MOST cross-platform replicated drugs (@10% tail) ===")
print(ov.head(12)[['MP','n_shared_drugs','spearman_rho','sciplex_n_10','tahoe_n_10','replicated_n_10']].to_string(index=False))
print("\n=== MPs by threshold-free reproducibility (Spearman over shared drugs), top 10 ===")
print(ov.sort_values('spearman_rho',ascending=False).head(10)[['MP','n_shared_drugs','spearman_rho','spearman_p','replicated_n_10']].to_string(index=False))
print(f"\nMPs with >=1 replicated drug @10%: {(ov['replicated_n_10']>0).sum()}/{len(ov)}")
print("saved ->",OUT)
print("DONE")
