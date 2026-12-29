from extensions import *
from extensions import _update_cov_from_posterior
import pandas as pd
from scipy.special import expit
def tree(u):
 F=Fit(u,0,141);df=pd.read_csv(f'../../../results/ana/E/appendix_d/hw_irtree/Unit{u}/item_parameters.csv')
 mask=df.channel.values=='h';n=len(mask);p=np.r_[np.zeros(n),np.full(n,.5)];rho=0.
 a=[];b=[];blocks=[]
 for i,((s,h),z) in enumerate(zip(F.states,F.X.T)):
  inds=[]
  for c,y in [('h',h[z]),('w',(s-h)[z])]:
   idx=np.where((df.item==i+1)&(df.channel==c))[0]
   inds.extend(idx)
   for r in range(1,len(idx)+1):
    a.append(y>=r);b.append(y>=r-1)
  blocks.append(np.array(inds))
 assert np.array_equal(np.concatenate(blocks),np.arange(n))
 hit,trial=np.array(a,float),np.array(b,float)
 def E():
  L=p[:n,None]+p[n:,None]*x;den=np.logaddexp(0,L)
  W=prior(B,rho,lp).reshape(len(x),-1)
  for ix in blocks:
   i,j=ix[0],ix[mask[ix].sum()]
   W-=np.log(-np.expm1(-den[i,:,None]-den[j,None,:]))
  X,Y=[hit[v].T@L[v]-trial[v].T@den[v] for v in (mask,~mask)]
  g=X.max(1);h=Y.max(1);X=np.exp(X-g[:,None]);Y=np.exp(Y-h[:,None])
  A=np.exp(W);U=X@A;V=Y@A.T;Z=(U*Y).sum(1)
  R=X*V/Z[:,None];S=Y*U/Z[:,None]
  M=A*((X/Z[:,None]).T@Y)
  H=np.zeros_like(L);T=H.copy()
  for v,P in [(mask,R),(~mask,S)]:H[v]=hit[v]@P;T[v]=trial[v]@P
  return (g+h+np.log(Z)).sum(),M,H,T,np.c_[R@x,S@x]
 for k,limit in [(11,30),(141,500)]:
  x,B,lp=grid(k)
  for it in range(1,limit+1):
   ll,M,H,T,Y=E();r=_update_cov_from_posterior(M.reshape(-1,1),B[1],B[2],917);change=abs(r-rho);rho=r
   for ix in blocks:
    z=np.r_[ix,ix+n];j=mask[ix].sum()
    def Q(t):
     l=t[:4,None]+t[4:,None]*x;D=np.logaddexp(0,l);P=expit(l);g=P*T[ix]-H[ix]
     a=-D[0,:,None]-D[j,None,:];den=-np.expm1(a)
     q=(D*T[ix]-l*H[ix]).sum()+(M*np.log(den)).sum()
     C=M*np.exp(a)/den;g[0]+=C.sum(1)*P[0];g[j]+=C.sum(0)*P[j]
     return q,np.r_[g.sum(1),g@x]
    if it==1:
     v=np.arange(8)/10;assert abs((Q(p[z]+1e-5*v)[0]-Q(p[z]-1e-5*v)[0])/2e-5-Q(p[z])[1]@v)<.001
    opt=minimize(Q,p[z],jac=True,method='L-BFGS-B',bounds=[(None,None)]*4+[(0,None)]*4,options=dict(maxiter=100,maxfun=300,ftol=1e-10,gtol=1e-5))
    change=max(change,abs(opt.x-p[z]).max());p[z]=opt.x
   print(u,k,it,ll,change,rho,flush=True)
   if k==141 and change<1e-4:break
 ll,M,H,T,Y=E()
 np.savez(f'emout/tree{u}',p=np.r_[p,rho],E=Y,D=-2*ll,q=len(p)+1,success=change<1e-4,nit=it)
for u in [1,2]:tree(u)
