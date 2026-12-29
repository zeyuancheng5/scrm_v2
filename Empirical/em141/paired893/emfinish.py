from scipy.special import softmax
from extensions import *
from extensions import _update_cov_from_posterior
u,m=map(int,sys.argv[1:]);k=211 if m==3 else 141
F=Fit(u,m,k);F.X=F.X[~excluded];F.O=F.O[~excluded];F.N=len(F.X)
D=Path('paired893');p=np.load(D/f'refit{u}{m}.npz')['p']
x,B,lp=grid(k)
if m==3:B=F.B
for it in range(1,1001):
 b=F.beta(p);old=p.copy()
 if m==3:
  ll,e,prs,w=F.func(p,True);W=np.log(w)
  for v in b:W-=logsumexp(v.T@B,axis=0)
  M=softmax((F.O@np.hstack(b).T)@B+W,axis=1).sum(0)
  obs=np.c_[np.ones(F.N),e,np.zeros(F.N)].T@F.O
  B4=np.vstack([B,B[2]])
 else:
  rho=p[-1] if F.free else 0.;W=prior(B,rho,lp)
  for v in b:W-=logsumexp(v.T@B[:3],axis=0)
  ll,e,M=integrate(np.c_[F.O@np.hstack(b).T,np.zeros(F.N)],x,x,W.reshape(k,k));M=M.ravel();B4=B
  obs=e.T@F.O
  if F.free:p[-1]=_update_cov_from_posterior(M[:,None],B[1],B[2],F.N)
 assert abs(M.sum()-893)<1e-6
 for i,L in enumerate(F.size):
  z=slice(F.slices[3*i].start,F.slices[3*i+2].stop)
  t=np.ascontiguousarray(obs[:,F.idx[i]:F.idx[i+1]])
  mats=F.F[3*i:3*i+3];cut=np.cumsum([0]+[v.shape[1] for v in mats])
  def q(v):
   a=np.stack([mat@v[cut[j]:cut[j+1]] for j,mat in enumerate(mats)]+[np.zeros(L)])
   val,g=obj(B4,M,a,t)
   return val,np.concatenate([mat.T@g[j] for j,mat in enumerate(mats)])
  p[z]=minimize(q,p[z],method='L-BFGS-B',jac=True,bounds=F.bounds[z],options=dict(maxiter=100,ftol=1e-10,gtol=1e-5)).x
 change=max(np.abs(p-old).max(),np.abs(np.hstack(F.beta(p))-np.hstack(b)).max())
 if change<1e-4:break
assert change<1e-4
ll2=F.func(p,True)[0]
print(u,m,it,change,ll,ll2,flush=True)
np.savez(D/f'em{u}{m}.npz',p=p,ll=ll2,success=True,nit=it)
