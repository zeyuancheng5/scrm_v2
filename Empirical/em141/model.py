import os
for key in ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[key]='1'
import numpy as np,sys,json,time
from pathlib import Path
from scipy.special import logsumexp,roots_hermitenorm
from scipy.optimize import minimize
os.chdir(Path(__file__).resolve().parent)
data=Path('../../Sim3/Sim3_EQ141_fast/truth.json')
models=['SCRM','SCRM-h','SCRM-Linear','1D-NRM','2D-NRM_unr']
def load(u):
 n=2 if u==2 else 1
 truth=json.loads(data.read_text())
 base=truth[f'{n}_0']
 j=dict(m_design=base['m'],n_design=base['n'],state_design=base['states'],N=len(base['states']),P=917,models={},initial={})
 for m,name in enumerate(models):
  table=truth[f'{n}_{m}']
  j['models'][name.replace('_unr','(unr)')]={'rho':table['rho']}
  for i,(st,beta) in enumerate(zip(table['states'],table['beta'])):
   a,h=np.array(st).T; r=h if m==1 else 2*h-a
   c,l,z=np.asarray(beta)
   if m<2:
    coeff=np.r_[c,l[np.unique(a,return_index=True)[1]],z[np.unique(r,return_index=True)[1]]]
   elif m==2:coeff=np.r_[c,np.polyfit(a,l,1)[0],np.polyfit(r,z,1)[0]]
   else:coeff=np.r_[c,l,z]
   j['initial'][name+'__item_'+str(i)]=coeff
 path=Path(os.environ.get('SCRM_PRIVATE','../../private_output'))/f'unit{n}.csv'
 if not path.exists():raise FileNotFoundError('Restricted inputs required. See Empirical/README.md')
 x=np.loadtxt(path,delimiter=',',dtype=int)
 return j,x,[np.array(t).T for t in j['state_design']]
def mask(u):
 j,x,states=load(u)
 return np.stack([s[y] for (s,h),y in zip(states,x.T)]).T
if os.environ.get('SCRM_PRIVATE'):
 excluded=(mask(1)==1).all(1)&(mask(2)>1).any(1)
else:excluded=None
def axes(k,m):
 if k<0:
  t,w=roots_hermitenorm(-k);lw=np.log(w)+t**2/2
  return t,t if m!=3 else np.zeros(1),lw[:,None]+(lw[None,:] if m!=3 else 0)
 n={281:121,351:161}.get(k,k) if m<3 else k
 return np.linspace(-7,7,k),np.linspace(-7,7,n) if m!=3 else np.zeros(1),0
def center(n):return np.eye(n)-1/n
class Fit:
 def __init__(self,u,m,k,fixed=False):
  j,x,states=load(u);self.u=u;self.m=m;self.k=k;self.free=m<3 and not fixed
  self.t,self.v,self.offset=axes(k,m)
  self.X=x if u!=3 else x[~excluded];self.states=states
  self.N=len(self.X);self.F=[];self.init=[];self.bounds=[];self.size=[];self.q=int(self.free)
  z={key:np.array(v) for key,v in j['initial'].items()}
  self.rho=j['models'][models[m].replace('_unr','(unr)')]['rho'] or 0
  for i,(s,h) in enumerate(states):
   p=z[models[m]+'__item_'+str(i)];L=len(s);r=h if m==1 else 2*h-s
   def add(M,y,positive=False):
    if m>=3 and len(y):
     M=np.vstack([M[:-1,:-1]*0+np.eye(len(y)-1),-np.ones(len(y)-1)]) if len(y)==L else np.vstack([np.zeros(len(y)-1),np.eye(len(y)-1),-np.ones(len(y)-1)])
     y=y[:-1]
    self.init.extend(y);self.bounds.extend([(0,None) if positive else ((-15,15) if m>=3 else (None,None))]*len(y));self.F.append(M)
   add(center(L),p[:L]);self.q+=L-1
   if m<2:
    for a,b in [(s,p[L:L+4]),(r,p[L+4:])]:
     n=len(b);add((center(n)@np.tri(n)[:,1:])[a-a.min()],np.maximum(np.diff(b),0),True);self.q+=n-1
   elif m==2:
    for a,b in zip([s,r],p[-2:]):add((a-a.mean())[:,None],[b],True)
    self.q+=2
   else:
    add(center(L),p[L:2*L]);self.q+=L-1
    if m==3:add(np.empty((L,0)),[])
    elif i==0:
     A=np.zeros((L,L-1));A[1:]=center(L-1);add(A,p[2*L+1:]);self.q+=L-2
    else:add(center(L),p[2*L:]);self.q+=L-1
   self.size.append(L)
  if self.free:self.init.append(self.rho);self.bounds.append((-.98,.98))
  self.init=np.array(self.init)
  self.slices=[];a=0
  for M in self.F:self.slices.append(slice(a,a+M.shape[1]));a+=M.shape[1]
  self.B=np.stack([np.ones(len(self.t)*len(self.v)),np.repeat(self.t,len(self.v)),np.tile(self.v,len(self.t))])
  self.O=np.column_stack([np.eye(n)[self.X[:,i]] for i,n in enumerate(self.size)])
  self.idx=np.cumsum([0]+self.size)
 def beta(self,p):
  b=[M@p[z] for M,z in zip(self.F,self.slices)]
  return [np.stack(b[i:i+3]) for i in range(0,len(b),3)]
 def func(self,p,info=False):
  rho=p[-1] if self.free else 0
  b=self.beta(p);coef=self.O@np.hstack(b).T
  g,h=self.t[:,None],self.v[None,:];D=1-rho*rho
  logw=self.offset-(g*g+h*h-2*rho*g*h)/(2*D);logw-=logsumexp(logw)
  lw=logw.ravel().copy();prs=[]
  for B in b:
   eta=B.T@self.B;mx=eta.max(0);E=np.exp(eta-mx);den=E.sum(0);prs.append(E/den);lw-=mx+np.log(den)
  t=coef[:,1,None]*self.t;v=coef[:,2,None]*self.v
  W=lw.reshape(logw.shape); shift=W.max(1);W=W-shift[:,None];t+=shift;shift=W.max(0);W=W-shift;v+=shift
  mt=t.max(1);mv=v.max(1);T=np.exp(t-mt[:,None]);V=np.exp(v-mv[:,None])
  A=np.exp(W);U=T@A;Z=(U*V).sum(1)
  bad=Z<1e-260
  if bad.any():
   Z[bad]=1;T[bad]=0;V[bad]=0
  ll=(coef[:,0]+mt+mv+np.log(Z)).sum()
  eap=np.column_stack([np.ones(len(T)),((V@A.T)*T)@self.t/Z,(U*V)@self.v/Z])
  mass=(T.T@(V/Z[:,None]))*A
  for ix in np.where(bad)[0]:
   a=coef[ix]@self.B+lw;den=logsumexp(a);po=np.exp(a-den)
   ll+=den-coef[ix,0]-mt[ix]-mv[ix];mass+=po.reshape(mass.shape);eap[ix]=self.B@po
  if info:return ll,eap[:,1:],prs,np.exp(logw.ravel())
  emp=eap.T@self.O;grad=np.zeros_like(p)
  Q=self.B*mass.ravel()
  for i,pr in enumerate(prs):
   G=emp[:,self.idx[i]:self.idx[i+1]]-Q@pr.T
   for j in range(3):
    a=3*i+j;grad[self.slices[a]]=G[j]@self.F[a]
  if self.free:grad[-1]=((mass-self.N*np.exp(logw))*((1+rho*rho)*g*h-rho*(g*g+h*h))/D**2).sum()
  return -ll,-grad
 def run(self,path,start=None):
  p=self.init.copy() if start is None else start.copy()
  ll=self.func(p)[0];print(path,'start',ll*2,flush=True)
  scale=np.ones(len(p))
  if self.free:scale[-1]=.15
  def fn(y):
   f,g=self.func(y*scale);return f,g*scale
  bounds=[(None if a is None else a/c,None if b is None else b/c) for (a,b),c in zip(self.bounds,scale)]
  fit=minimize(fn,p/scale,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=5000,ftol=1e-13,gtol=2e-5,maxcor=25,maxls=40))
  p=fit.x*scale;grad=fit.jac.copy();grad[(p==0)&(grad>0)]=0;grad[(abs(p)==15)&(p*grad<0)]=0
  print(path,fit.success,fit.nit,fit.fun*2,max(abs(grad)),fit.message,flush=True)
  np.savez(path,p=p,ll=-fit.fun,nit=fit.nit,success=fit.success,grad=max(abs(grad)))
  return p
def get(u,m,k,fix=0):return Path(f'fits/{u}_{m}_{k}_{fix}.npz')
def fitjob(u,m):
 for fix in range(1+int(m<3)):
  p=None
  for k in [-31,141,141]:
   path=get(u,m,k,fix)
   if path.exists():p=np.load(path)['p'];continue
   F=Fit(u,m,k,fix)
   if fix and p is None:p=np.load(get(u,m,k))['p'][:-1]
   p=F.run(path,p)
if __name__=='__main__':fitjob(*map(int,sys.argv[1:]))
