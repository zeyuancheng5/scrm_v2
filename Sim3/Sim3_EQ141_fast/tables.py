from engine import names
import pandas as pd
import numpy as np
def summary(root,rows,final):
 print('Available fits',len(rows))
 if not rows:return
 a=pd.DataFrame(rows).sort_values(['unit','gen','rep','model'])
 assert not a.duplicated(['unit','gen','rep','model']).any()
 conv=a.groupby(['unit','gen','model']).agg(total=('ok','size'),converged=('ok','sum'),mean_iterations=('fine','mean'),mean_seconds=('seconds','mean')).reset_index()
 print(a.groupby(['unit','model']).agg(total=('ok','size'),converged=('ok','sum'),mean_sec=('seconds','mean')).round(1))
 if final:assert len(a)==4400 and len(conv)==44 and conv.total.eq(100).all()
 out=root/('tables' if final else 'partial');out.mkdir(exist_ok=True)
 def write(df,n):df.to_csv(out/(n+'.csv'),index=False)
 write(a,'fits');write(conv,'convergence')
 candidates={'part1':names[:4],'included':names}
 results=[];choices=[]
 index={(u,g):{r:v.set_index('model') for r,v in b.groupby('rep')} for (u,g),b in a.groupby(['unit','gen'])}
 for (u,g),groups in index.items():
  cases={}
  if g in names[:4]:cases['part1']=names[:4]
  if g in [names[0],names[4]]:
   cases['included']=names
   cases['omitted']=[m for m in names if m!=g]
  for case,mods in cases.items():
   valid=[(r,b.loc[mods]) for r,b in groups.items() if set(mods)<=set(b.index) and b.loc[mods,'ok'].eq(1).all()]
   for metric in ['D','AIC','BIC','CAIC']:
    counts=dict.fromkeys(mods,0)
    for r,b in valid:
     winner=b[metric].idxmin();counts[winner]+=1
     choices.append(dict(unit=u,gen=g,rep=r,case=case,criterion=metric,winner=winner,SRMSR_joint=b.loc[winner,'SRMSR_joint'],MAE_x1000=b.loc[winner,'cat_mae_x1e3']))
    for m,n in counts.items():
     results.append(dict(unit=u,gen=g,case=case,criterion=metric,model=m,eligible=len(valid),selected=n,pct=100*n/len(valid) if valid else np.nan))
 write(pd.DataFrame(results),'selection')
 write(pd.DataFrame(choices,columns=['unit','gen','rep','case','criterion','winner','SRMSR_joint','MAE_x1000']),'winners')
 b=a[a.gen.isin([names[0],names[4]]) & a.ok.eq(1)]
 write(b.groupby(['unit','gen','model']).agg(N=('ok','size'),MAE_x1000=('cat_mae_x1e3','mean'),SRMSR_joint=('SRMSR_joint','mean'),above05=('SRMSR_joint',lambda x:sum(x>.05))).reset_index(),'absolute_fit')
 print('Tables:',out)
