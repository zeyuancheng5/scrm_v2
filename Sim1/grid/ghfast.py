"""EQ71. Compressed affine design, posterior moments and sufficient statistics."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from numba import njit
import estimators.scrm_r.mstep as rm
import estimators.scrm_h.mstep as hm
import estimators.scrm_r.fit as rf
import estimators.scrm_h.em as hf
axis=np.linspace(-7,7,71)
n=len(axis);K=n*n
B=np.column_stack([np.ones(K),np.repeat(axis,n),np.tile(axis,n)])
def design(s):
 b=s.build_design(np.array([0.,1.,0.]),np.array([0.,0.,1.]))
 assert not b.offset.any()
 b.X[1:]-=b.X[0]
 return b
class Moments:
 def sum(self,axis):
  assert axis==1
  return self.mass
 def counts(self,i,idx):
  # Exact category posterior masses needed only for clipped candidate logits.
  if self.full is not None:return self.full[idx,self.slices[i]]
  if hasattr(self,"mask"):
   hit=self.mask[idx]
   if hit.any():
    out=np.empty((len(idx),self.slices[i].stop-self.slices[i].start))
    out[hit]=self.clipped[self.loc[idx[hit]],self.slices[i]]
    if not hit.all():out[~hit]=self.counts(i,idx[~hit])
    return out
  LP=self.logprior[idx,None]+(B[idx]@self.co.T)-self.ll[None,:]
  return np.exp(LP)@self.O[:,self.slices[i]]
def step(specs,params,response_index,bundles,weight,**kw):
 X=response_index;w=Moments();w.full=None
 sizes=[s.S for s in specs];ends=np.cumsum([0]+sizes)
 w.slices=[slice(a,b) for a,b in zip(ends,ends[1:])]
 w.O=np.hstack([np.eye(l)[x] for l,x in zip(sizes,X.T)])
 C=np.hstack([b.X@p for b,p in zip(bundles,params)])
 w.co=w.O@C.T
 eta=B@C
 clipped=np.max(np.abs(eta))>75
 np.clip(eta,-75,75,out=eta)
 lp=np.log(np.maximum(weight,1e-300))
 for sl in w.slices:lp-=logsumexp(eta[:,sl],axis=1)
 w.logprior=lp
 mask=(np.abs(eta)>=75).any(1) if clipped else None
 if not clipped or mask.sum()<K//2:
  # Shift each axis before forming the two separable exponentials.
  A=lp.reshape(n,n);sh=A.max(1);A=A-sh[:,None];sv=A.max(0);A=np.exp(A-sv)
  if clipped:A.ravel()[mask]=0.
  t=w.co[:,1,None]*axis+sh;v=w.co[:,2,None]*axis+sv
  mt=t.max(1);mv=v.max(1);T=np.exp(t-mt[:,None]);V=np.exp(v-mv[:,None])
  U=T@A;Z=(U*V).sum(1)
  if Z.min()>1e-120:
   w.ll=w.co[:,0]+mt+mv+np.log(Z)
   w.mass=((T.T@(V/Z[:,None]))*A).ravel()
   w.e=np.column_stack([np.ones(len(X)),((V@A.T)*T)@axis/Z,(U*V)@axis/Z])
   if clipped:
    # Exactly integrate the exceptional nodes where state logits hit the cap.
    ix=np.flatnonzero(mask);w.loc=np.cumsum(mask)-1;w.mask=mask
    nz=eta[ix];use=np.flatnonzero((np.abs(nz)>=75).any(0))
    diff=nz[:,use]-B[ix]@C[:,use]
    w.clipped=np.zeros_like(nz);w.mass[:]=0.;w.e[:,0]=1.
    for j in range(0,len(X),128):
     sl=slice(j,j+128)
     l=w.co[sl]@B[ix].T+lp[ix]+w.O[sl][:,use]@diff.T
     mx=np.maximum(w.ll[sl],l.max(1))
     post=np.exp(l-mx[:,None]);old=np.exp(w.ll[sl]-mx)
     den=old+post.sum(1);post/=den[:,None];share=old/den
     w.ll[sl]=mx+np.log(den)
     w.e[sl]=share[:,None]*w.e[sl]+post@B[ix]
     w.clipped+=post.T@w.O[sl]
     Z[sl]=np.divide(Z[sl],share,out=np.full_like(share,np.inf),where=share>0)
    w.mass=((T.T@(V/Z[:,None]))*A).ravel()
    w.mass[ix]=w.clipped[:,w.slices[0]].sum(1)
   w.obs=w.e.T@w.O
   return w,float(w.ll.sum())
 # Blocked fallback preserves the original +/-75 cap and log-domain integration.
 w.full=np.zeros_like(eta);w.e=np.zeros((len(X),3));w.ll=np.empty(len(X))
 for j in range(0,len(X),64):
  sl=slice(j,j+64)
  a=w.O[sl]@eta.T+lp
  w.ll[sl]=logsumexp(a,axis=1)
  post=np.exp(a-w.ll[sl,None]);w.e[sl]=post@B;w.full+=post.T@w.O[sl]
 w.mass=w.full[:,w.slices[0]].sum(1)
 w.obs=B.T@w.full
 return w,float(w.ll.sum())
@njit(cache=True)
def objective(L,R,x,W,grad):
 s=L.shape[1];buf=np.empty(s);loss=0.
 for i in range(len(x)):
  for j in range(len(x)):
   v=W[i*len(x)+j]
   if v==0.:continue
   z=0.
   for a in range(s):
    b=L[i,a]*R[j,a]
    b=min(3.7332419967990015e32,max(2.6786369618080778e-33,b))
    buf[a]=b;z+=b
   loss+=v*np.log(z)
   scale=v/z
   for a in range(s):
    h=buf[a]*scale
    grad[0,a]+=h;grad[1,a]+=h*x[i];grad[2,a]+=h*x[j]
 return loss
def update(module,specs,params,bundles,w,response_index,maxiter,**kw):
 out=[]
 for i,(s,b,p) in enumerate(zip(specs,bundles,params)):
  fmap=module._get_freemap(s);u0=fmap.extract(p)
  obs=w.obs[:,w.slices[i]]
  def fun(u):
   beta=fmap.embed(u);c=b.X@beta
   bound=np.abs(c[0])+np.max(np.abs(axis))*(np.abs(c[1])+np.abs(c[2]))
   if bound.max()>600:
    eta=np.clip(B@c,-75,75);lz=logsumexp(eta,axis=1)
    value=w.mass@lz-(w.counts(i,np.arange(K))*eta).sum()
    g=B.T@(np.exp(eta-lz[:,None])*w.mass[:,None])-obs
   else:
    L=np.exp(c[0]+axis[:,None]*c[1]);R=np.exp(axis[:,None]*c[2])
    g=np.zeros_like(c)
    value=objective(L,R,axis,w.mass,g)-(obs*c).sum()
    g-=obs
    if bound.max()>75:
     eta=B@c;idx=np.flatnonzero((np.abs(eta)>75).any(1))
     value+=(w.counts(i,idx)*(eta[idx]-np.clip(eta[idx],-75,75))).sum()
   grad=b.X.reshape(-1,len(beta)).T@g.ravel()
   if module is rm:return rm._mstep_u_objective(u,fmap,s,value,grad,len(response_index))
   return value,fmap.chain_grad(grad,u)
  res=minimize(fun,u0,jac=True,method='L-BFGS-B',bounds=module._get_free_bounds(s,fmap),options=dict(maxiter=maxiter,maxfun=max(20,3*maxiter),ftol=1e-10,gtol=1e-5))
  v=fmap.embed(res.x)
  out.append(s.normalize_params(v) if hasattr(s,'normalize_params') else v)
 return out
def install(mod,ms,bn,mn):
 oldb=getattr(mod,bn);oldm=getattr(mod,mn);olde=mod.e_step_cached;oldp=mod._eap_from_w
 def build(specs,th0,th1):
  if len(th0)!=K:return oldb(specs,th0,th1)
  assert np.array_equal(th0,B[:,1]) and np.array_equal(th1,B[:,2])
  return [design(s) for s in specs]
 def e(*a,**kw):return (step if len(a[4])==K else olde)(*a,**kw)
 def m(*a,**kw):
  if isinstance(a[3],Moments):return update(ms,*a,**kw)
  return oldm(*a,**kw)
 def eap(w,*a):
  if not isinstance(w,Moments):return oldp(w,*a)
  pair=(w.e[:,1],w.e[:,2])
  return pair if ms is rm else (*pair,np.zeros(len(w.e)))
 setattr(mod,bn,build);setattr(mod,mn,m);mod.e_step_cached=e;mod._eap_from_w=eap
install(rf,rm,'_build_cached_bundles','_mstep_cached')
install(hf,hm,'build_cached_bundles','m_step_items')
