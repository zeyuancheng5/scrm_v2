"""Run with path to regenerated S6/raw directory."""
import sys,numpy as np,pandas as pd
from pathlib import Path
out=Path(__file__).parent/'results'
t=pd.read_csv(out/'metrics/nested_lrt_by_rep.csv').query('rho_true==0 and nested_lrt_valid==1')
rows=[]
for r in t.itertuples():
 row=[r.nm,r.rep,r.reject_05];n=r.n
 for m in ['M0','M1']:
  d=Path(sys.argv[1])/r.nm/'rho0.0'/f'rep{r.rep:04d}'/('fit_'+m)
  p=np.stack([np.load(d/f'param_hat_{i}.npy') for i in range(20)])
  for z in [p[:,-2*n-1:-n-1],p[:,-n-1:]]:
   row.append((np.diff(z,axis=1)<=1e-6).sum())
 rows.append(row)
df=pd.DataFrame(rows,columns='nm rep reject05 M0_s M0_r M1_s M1_r'.split())
print(df.shape,df.iloc[:,2:].sum(),(df.M0_s+df.M0_r>0).sum())
df.to_csv(out/'boundaries.csv',index=False)
