import numpy as np,pandas as pd,json
from scipy.special import softmax
from pathlib import Path
rows=[]
x,w=np.polynomial.hermite_e.hermegauss(101);w/=w.sum()
for u in [1,2]:
 for model in ['MRM','MRM_LD']:
  p=Path(f'option_mcmc/Unit{u}/{model}')
  data=json.loads((p/'stan_data.json').read_text())
  Z=np.array(data['Z']);Y=Z[np.array(data['y'])-1]
  v=pd.read_csv(p/'posterior_summary.csv',index_col=0)['mean']
  for i,W in enumerate(np.array(data['W']),1):
   a,d=[np.array([v[f'{t}[{i},{o}]'] for o in range(1,5)]) for t in 'ad']
   b=v.get(f'a_star[{i}]',0)
   ac,aw=a[W>0].mean(),a[W<0].mean()
   s,r=(ac+aw)/2,(ac-aw)/2
   z=Z@W
   def prob(t):
    return w@softmax((d+t*a)@Z.T+b*x[:,None]*z,axis=1)
   change=(prob(1)-prob(-1))@Z
   y=Y[:,i-1]
   q=np.corrcoef(y.T)[np.triu_indices(4,1)]
   rows.append(dict(unit=u,model=model,item=i,m=sum(W>0),ac=ac,aw=aw,s=s,r=r,res=np.std(a-s-r*W),allpos=int(min(a)>0),posw=sum(a[W<0]>0),b=b,ds=change.sum(),dr=change@W,avgcor=q.mean(),maxcor=q.max()))
df=pd.DataFrame(rows)
df.to_csv('option_channel_comparison.csv',index=False)
print(df.groupby(['unit','model']).mean().round(3).T)
print(df.groupby(['unit','model','m'])[['s','r','ds','dr','avgcor','maxcor']].mean().round(2))
