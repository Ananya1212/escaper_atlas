import sys; sys.argv=['x','--seed','0','--lines','A549']
import numpy as np, pandas as pd, anndata as ad
import run_drivers_perturbation as DP
atlas=pd.read_csv('results/seed_0/escaper_atlas_full.csv')
vn=DP._vars('A549')
print('computing signature axis A549...')
t,_,_,_,_=DP.signature_axis('A549',atlas,0,vn)
print('axis ok, shape',None if t is None else t.shape)
axes={'A549':t}
print('running perturbation_experiment...')
r=DP.perturbation_experiment('A549',atlas,0,vn,axes)
print('RESULT:',r)
