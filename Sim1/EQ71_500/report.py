import numpy as np,pandas as pd
from pathlib import Path
def report(files,root):
 rows=[];raw=[]
 for file in files:
  n,m,J,r=map(int,file.stem.split('_'));k=m*(n-m)+n
  with np.load(file) as a,np.load(root/file.name) as b:
   old,new=int(a['ghok']),int(b['ok'])
   rows.append([n,m,J,r,old,new,old*new,int(b['it']),float(b['change']),float(b['sec'])])
   for g,p,ok in [('GH31',a['gh'],old),('EQ71',b['p'],new)]:
    assert p.shape==a['truth'].shape and np.isfinite(p).all()
    if not ok:continue
    for q,e in zip(['tau','lambda','zeta'],np.split(p-a['truth'],[k,k+n],axis=1)):
     raw.append([n,m,J,r,g,q,old*new,np.mean(e**2)**.5,e.mean(0)])
 out=Path('tables');out.mkdir(exist_ok=True)
 a=pd.DataFrame(rows,columns='n m J rep GH31 EQ71 paired fine change seconds'.split())
 a.to_csv(out/'replications.csv',index=False)
 counts=a.groupby(['n','m','J'])[['GH31','EQ71','paired']].sum()
 print(counts);counts.to_csv(out/'counts.csv')
 df=pd.DataFrame(raw,columns='n m J rep grid parameter paired rmse bias'.split())
 data=[];positions=[]
 for scope,t in [('paired',df[df.paired==1]),('all_converged',df)]:
  for keys,x in t.groupby(['n','m','J','grid','parameter']):
   v=np.stack(x.bias).mean(0)
   data.append([scope,*keys,len(x),abs(v).mean(),x.rmse.mean(),v[0],v[-1]])
   for j,b in enumerate(v):positions.append([scope,*keys,j,b])
 fields=['scope','n','m','J','grid','parameter']
 pd.DataFrame(positions,columns=fields+['index0','signed_bias']).to_csv(out/'position_bias.csv',index=False)
 t=pd.DataFrame(data,columns=fields+['N','mean_abs_bias','mean_rmse','first_bias','last_bias'])
 t.to_csv(out/'comparison.csv',index=False)
 u=t.groupby(['scope','J','grid','parameter'])[['mean_abs_bias','mean_rmse','first_bias','last_bias']].mean()
 u.to_csv(out/'across_structures.csv')
 print(u.loc['paired'].round(5))
 if len(files)==500:
  all8=pd.concat([t,pd.read_csv('six.csv').assign(n=6)],ignore_index=True)
  all8.to_csv(out/'eight_details.csv',index=False)
  grp=all8.groupby(['scope','grid','parameter'])
  avg=grp[['mean_abs_bias','mean_rmse','first_bias','last_bias']].mean()
  avg['structures']=grp.size();avg['replications']=grp.N.sum()
  avg.loc[avg.structures!=8,['mean_abs_bias','mean_rmse','first_bias','last_bias']]=np.nan
  avg.to_csv(out/'eight_structures.csv')
  print('Eight structures, equally weighted. all_converged GH31 matches manuscript; paired for common converged data sets.')
  print(avg.xs('zeta',level='parameter').round(6).to_string())
