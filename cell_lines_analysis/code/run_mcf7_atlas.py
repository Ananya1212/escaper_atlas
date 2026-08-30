import anndata as ad, numpy as np, pandas as pd
from sklearn.decomposition import IncrementalPCA
line='MCF7'
a=ad.read_h5ad("data/sciplex_complete_middle_subset.h5ad", backed='r')
obs=a.obs; ct=obs['cell_type'].values
m=np.where(ct==line)[0]
o=obs.iloc[m]; ctrl=o['control'].values; pn=o['product_name'].values
dv=o['dose_val'].values; nc=o['n_counts'].values; pathway=o['pathway_level_1'].values
lc=np.log1p(nc).astype(np.float32); lc=(lc-lc.mean())/lc.std()
n=len(m); CH=20000; lclc=float(lc@lc)
def chunks():
    for i in range(0,n,CH):
        sl=m[i:i+CH]; Xc=a.X[sl]; Xc=Xc.toarray() if not isinstance(Xc,np.ndarray) else Xc
        yield i, Xc.astype(np.float32)
gsum=np.zeros(2000); lcX=np.zeros(2000)
for i,Xc in chunks(): gsum+=Xc.sum(0); lcX+=lc[i:i+Xc.shape[0]]@Xc
gmean=(gsum/n).astype(np.float32); beta=(lcX/lclc).astype(np.float32)
gsq=np.zeros(2000)
for i,Xc in chunks():
    R=Xc-gmean-np.outer(lc[i:i+Xc.shape[0]],beta); gsq+=(R**2).sum(0)
gstd=np.sqrt(gsq/n).astype(np.float32)+1e-8
ipca=IncrementalPCA(n_components=25,batch_size=CH)
for i,Xc in chunks():
    R=(Xc-gmean-np.outer(lc[i:i+Xc.shape[0]],beta))/gstd; np.clip(R,-10,10,out=R); ipca.partial_fit(R)
Z=np.empty((n,25),np.float32)
for i,Xc in chunks():
    R=(Xc-gmean-np.outer(lc[i:i+Xc.shape[0]],beta))/gstd; np.clip(R,-10,10,out=R); Z[i:i+Xc.shape[0]]=ipca.transform(R)
lcc=np.where(ctrl==1)[0]; mu=Z[lcc].mean(0); ci=np.linalg.pinv(np.cov(Z[lcc].T)+1e-3*np.eye(25))
cd=Z[lcc]-mu; th=np.percentile(np.sqrt(np.einsum('ij,jk,ik->i',cd,ci,cd)),90)
rows=[]
for d in [x for x in np.unique(pn) if x!='control']:
    for dose in [0.001,0.01,0.1,1.0]:
        li=np.where((pn==d)&(ctrl==0)&np.isclose(dv,dose))[0]
        if len(li)>=30:
            dd=Z[li]-mu; md=np.sqrt(np.einsum('ij,jk,ik->i',dd,ci,dd))
            rows.append(dict(line=line,drug=d,dose=dose,pathway=pathway[li][0],n=len(li),escaper_frac=float((md<=th).mean())))
pd.DataFrame(rows).to_csv("code/results/atlas_MCF7.csv",index=False)
print(f"MCF7 DONE: {len(rows)} conditions")
