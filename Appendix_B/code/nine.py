import sys
sys.path.insert(0,'.')
exec(open('summary.py').read().split('rows=[]')[0])
from gh_probe import *
def square(k,m):
 if k<0:return gh(k,m)
 x=np.linspace(-7,7,k)
 return x,x,0
M.axes=square
root=Path('grid_s4')
old=pd.read_csv('../grid211/appB/comparison.csv').set_index(['u','k'])
rows=[]
for u in (1,2):
 for m in (0,1,2):
  for k in (-71,-101,-141,-211,71,101,141,211,281):
   path=root/f'{u}_{m}_{k}.npz'
   if m==0 and (u,k) in old.index:
    row=old.loc[u,k];path=Path('../grid211')/row.source
    want=row.D;assert row.ok
   elif path.exists():
    z=np.load(path);want=-2*float(z['ll']);assert z['ok'],path
   else:continue
   z=np.load(path);G=Fit(u,m,k);a=[]
   assert len(G.t)==len(G.v) and (k<0 or len(G.t)==k)
   for i,L in enumerate(G.size):
    v=z[f'arr_{i}'];a.extend(v[:L])
    if m==2:a.extend(v[L:])
    else:a.extend(np.r_[np.diff(v[L:L+4]),np.diff(v[L+4:])])
   p=np.r_[a,float(z['rho'])]
   ll,e,P,w=G.func(p,True)
   if abs(-2*ll-want)>1e-4:print(path,-2*ll-want)
   fit=abs_fit(G.X,[x.T for x in P],w,*channels(G),list(range(len(G.size))),load(u)[0]['state_design'])
   b=G.beta(p)
   s,r=np.mean([np.ptp(x[1:],axis=1) for x in b],axis=0)
   np.save(root/f"eap_{u}_{m}_{k}",e)
   E=np.load(f'fits/eap{u}_{m}.npy')
   C=[cor(i,j) for i,j in zip(e.T,E.T)]
   q=G.q
   rows.append(dict(u=u,m=m,k=k,D=-2*ll,rho=p[-1],s=s,r=r,mae=fit['cat_mae_x1e3'],sr=fit['SRMSR_joint'],phi=C[0],theta=C[1],maxE=abs(E-e).max(),A=-2*ll+2*q,B=-2*ll+np.log(G.N)*q,C=-2*ll+(1+np.log(G.N))*q,source=str(path)))
df=pd.DataFrame(rows)
df.to_csv(root/'nine.csv',index=False)
print(df.iloc[:,:12].round(5).to_string(index=False))
for c in 'ABC':
 t=df.pivot(index=['u','k'],columns='m',values=c).dropna()
 print(c,t.apply(lambda x:''.join(map(str,np.argsort(x.values))),axis=1).to_dict())
