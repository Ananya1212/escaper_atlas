import numpy as np, pandas as pd
import run_drivers_perturbation as DP
atlas=pd.read_csv('results/seed_0/escaper_atlas_full.csv')
vn=DP._vars('A549')
t=DP.signature_axis('A549',atlas,0,vn); print('axis ok',t.shape)
r=DP.perturbation_experiment('A549',atlas,0,vn,{'A549':t})
print('RESULT:',r)
