exec(open('summary.py').read().split('rows=[]')[0])
from gh_probe import *
F,p=params(1);a,b=F.func(p,True)[:2]
X=np.linspace(-4,4,8001)
def betas(G,q):return np.hstack(G.beta(q))
rows=[]
for label,k in [('direct',211),('equal',211),('thin',211)]+[(f'GH{n}',-n) for n in [211,401,601,801,1001,1201]]:
 if label=='direct':G,q=F,p
 else:
  path={'equal':'equal_em211.npz','thin':'../../review_checks/refits/917_211.npz'}.get(label,f'five{-k}.npz')
  if not Path(path).exists():continue
  G=Fit(1,0,k);z=np.load(path);w=[]
  for i,L in enumerate(G.size):
   t=z[f'arr_{i}'];w.extend([*t[:L],*np.diff(t[L:L+4]),*np.diff(t[L+4:])])
  q=np.r_[w,z['rho']]
 ll,e,P,h=G.func(q,True);fit=abs_fit(G.X,[v.T for v in P],h,*channels(G),list(range(14)),load(1)[0]['state_design'])
 if label=="thin":G=F
 I=info(G.beta(q),X,X*0)[0]
 rows.append([label,-2*ll,2*(F.func(q)[0]+a),q[-1],*[inc(G,q,i).sum(1).mean() for i in [1,2]],fit['cat_mae_x1e3'],fit['SRMSR_joint'],I.max(),X[I.argmax()],*abs(b-e).max(0),abs(betas(F,p)-betas(G,q)).max()])
df=pd.DataFrame(rows,columns='K D commonDelta rho S R MAE SR peak loc phi theta item'.split());print(df.to_string(index=False));df.to_csv('equal_comparison.csv',index=False)
