from pathlib import Path
import pandas as pd,numpy as np,json
base=Path(__file__).resolve().parents[1]/'output'
a=pd.read_csv(base.parent/'results/gen_index.csv').rename(columns={'kappa_s':'s','kappa_r':'r'})
scores=[]
for r in a.itertuples():
 d=base/'raw'/r.nm/f'kappa_s{r.s:g}_kappa_r{r.r:g}'/f'rep{r.rep:04d}'
 active=min(r.s,r.r)>.1
 if not json.loads((d/'fit_2D-NRM_unr.json').read_text())['converged']:continue
 x=np.load(d/'theta_2D-NRM_unr.npy')
 t=np.column_stack([np.load(d/(j+'_true.npy')) for j in ['gamma','theta']]);t-=t.mean(0);x-=x.mean(0)
 def store(m,y):
  c=abs(np.corrcoef(y.T,t.T)[:2,2:])
  if m!='P' and c.trace()<c[::-1].trace():c=c[::-1]
  scores.append([r.nm,r.s,r.r,r.rep,active,m,*c[0],*c[1,::-1]])
 store('raw',x)
 if not active:continue
 u,_,vt=np.linalg.svd(x.T@t);store('P',x@u@vt)
 p=np.load(d/'params_2D-NRM_unr.npy',allow_pickle=True).astype(float)
 M=np.array([i.ravel() for i in np.split(p,3,1)[1:]]).T
 for m in ['U','K']:
  if m=='K':M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
  h,j=M.T;q=h*h-j*j;w=2*h*j;q-=q.mean();w-=w.mean()
  ang=np.radians(round(np.degrees(np.arctan2(2*q@w,q@q-w@w))/4%90,1)%90)
  c,s=np.cos(ang),np.sin(ang);store(m,x@np.array([[c,-s],[s,c]]))

t=pd.DataFrame(scores,columns='nm s r rep active model pp pt tt tp'.split())
t.to_csv(base/'rotation_metrics.csv',index=False)
print(t[t.active].groupby(['model','nm','s','r'])[['pp','pt','tt','tp']].mean().groupby('model').mean())
