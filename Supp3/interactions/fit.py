import sys
sys.path.insert(0,'.')
from model import *
from numba import njit
root=Path('interactions')
@njit(fastmath=True,cache=True)
def integrate(co,x,y,W):
 n=len(co);M=np.zeros_like(W);E=np.zeros((n,4));ll=0.
 buf=np.empty_like(W);peaks=np.empty(len(x));pos=np.zeros(len(x),np.int64)
 for j in range(n):
  b,c,d=co[j,1:];mx=-1e300
  for i,t in enumerate(x):
   a=c+d*t;lo=0;hi=len(y)-1
   while hi>lo:
    k=(lo+hi)//2
    if W[i,k+1]-W[i,k]+a*(y[k+1]-y[k])>0:lo=k+1
    else:hi=k
   pos[i]=lo;peaks[i]=W[i,lo]+t*b+y[lo]*a;mx=max(mx,peaks[i])
  z=0.;u=0.;v=0.;h=0.
  left=np.zeros(len(x),np.int64);right=np.zeros(len(x),np.int64)
  for i,t in enumerate(x):
   if peaks[i]<mx-38:continue
   a=c+d*t;f=t*b-mx
   zz=0.;vv=0.
   for sign in (-1,1):
    k=pos[i] if sign==1 else pos[i]-1
    while k>=0 and k<len(y):
     l=W[i,k]+f+y[k]*a
     if l < -38:break
     r=np.exp(l);buf[i,k]=r;zz+=r;vv+=r*y[k];k+=sign
    if sign==1:right[i]=k
    else:left[i]=k+1
   z+=zz;u+=zz*t;v+=vv;h+=vv*t
  for i in range(len(x)):
   for k in range(left[i],right[i]):M[i,k]+=buf[i,k]/z
  ll+=co[j,0]+mx+np.log(z);E[j,0]=1;E[j,1]=u/z;E[j,2]=v/z;E[j,3]=h/z
 return ll,E,M
class Ext(Fit):
 def __init__(self,u,mode,k):
  super().__init__(u,0,k);self.mode=mode;self.base=np.load(get(u,0,141))['p'];self.n=len(self.base)
  self.B=np.vstack([self.B,self.B[1]*self.B[2]])
  num=[1,len(self.states),3*len(self.states)][mode]
  self.bounds+=[(0,None) if mode==2 else (None,None)]*num
  self.q+=num;self.start=np.r_[self.base,np.full(num,1. if mode==2 else 0.)]
 def obj(self,p,full=False):
  rho=p[self.n-1];w=p[self.n:];g,h=self.t[:,None],self.v[None,:];D=1-rho*rho
  lp=-(g*g+h*h-2*rho*g*h)/(2*D);lp-=logsumexp(lp);W=lp.ravel().copy()
  b=self.beta(p);B=[];prs=[]
  for i,(a,l,r) in enumerate(b):
   if self.mode==2:r=r*np.r_[1,w[3*i:3*i+3]][self.states[i][0]-1];d=0*l
   else:d=l*r*w[i if self.mode else 0]
   z=np.stack([a,l,r,d]);B.append(z)
   eta=z.T@self.B;mx=eta.max(0);P=np.exp(eta-mx);den=P.sum(0);W-=mx+np.log(den);prs.append(P/den)
  co=self.O@np.hstack(B).T
  ll,E,M=integrate(co,self.t,self.v,W.reshape(lp.shape))
  if full:return -2*ll,E[:,1:3],co,W
  emp=E.T@self.O;Q=self.B*M.ravel();grad=np.zeros_like(p)
  for i,pr in enumerate(prs):
   a,l,r=b[i];G=emp[:,self.idx[i]:self.idx[i+1]]-Q@pr.T
   if self.mode==2:
    idx=self.states[i][0]-1
    grad[self.n+3*i:self.n+3*i+3]=np.bincount(idx,G[2]*r)[1:]
    G[2]*=np.r_[1,w[3*i:3*i+3]][idx]
   else:
    j=i if self.mode else 0
    grad[self.n+j]+=G[3]@(l*r);G[1]+=G[3]*r*w[j];G[2]+=G[3]*l*w[j]
   for j in range(3):
    k=3*i+j;grad[self.slices[k]]=G[j]@self.F[k]
  grad[self.n-1]=((M-self.N*np.exp(lp))*((1+rho*rho)*g*h-rho*(g*g+h*h))/D**2).sum()
  return -ll,-grad
 def runfit(self,p,tag,tol=1e-10,lim=1500):
  scale=np.ones_like(p);scale[self.n-1]=.12
  if self.mode<2:scale[self.n:]=.025 if not self.mode else .13
  else:scale[self.n:]=1.5
  def fn(y):
   f,g=self.obj(y*scale);return f,g*scale
  bounds=[(None if a==None else a/c,None if b==None else b/c) for (a,b),c in zip(self.bounds,scale)]
  st=time.time()
  def report(y):
   nonlocal it
   it+=1
   if it%100==0:print(tag,it,fn(y)[0]*2,time.time()-st,flush=True)
  it=0
  fit=minimize(fn,p/scale,jac=True,bounds=bounds,method='L-BFGS-B',callback=report,options=dict(maxiter=lim,ftol=tol,gtol=1e-5,maxcor=30,maxls=50))
  p=fit.x*scale;D,E,*_=self.obj(p,True);g=fit.jac.copy();g[(p==0)&(g>0)]=0
  print(tag,fit.success,fit.nit,D,max(abs(g)),p[self.n:].min(),p[self.n:].max(),time.time()-st,flush=True)
  np.savez(root/(tag+'.npz'),p=p,D=D,E=E,q=self.q,grad=max(abs(g)),success=fit.success)
  return p
if __name__=='__main__':
 u,m=map(int,sys.argv[1:3]);tag=str(u)+str(m)
 F=Ext(u,m,141);p=F.start
 assert abs(F.obj(p)[0]-Fit(u,0,141).func(F.base)[0])<1e-6
 v=np.random.default_rng(9).normal(size=len(p));v/=np.linalg.norm(v);q=p+.001*v
 assert abs((F.obj(q+1e-5*v)[0]-F.obj(q-1e-5*v)[0])/2e-5-F.obj(q)[1]@v)<.0001
 if len(sys.argv)>3:p=np.load(root/sys.argv[3])['p'];tag+='b'
 G=Ext(u,m,141);p=G.runfit(p,tag+'coarse',2e-10,900)
 F.runfit(p,tag,1e-11,1800)
