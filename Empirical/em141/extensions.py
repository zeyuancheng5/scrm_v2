from model import *
sys.path[:0]=['../../shared','interactions']
from fit import Ext,integrate,njit
from estimators.scrm_r.fit import _update_cov_from_posterior
from scipy.special import softmax
@njit(cache=True)
def obj(B,M,b,obs):
 # complete-data objective from expected sufficient statistics
 n=b.shape[1];v=np.empty(n);g=-obs.copy();a=-(b*obs).sum()
 for j in range(len(M)):
  if M[j]==0:continue
  x,y,z=B[1,j],B[2,j],B[3,j]
  mx=-1e300
  for t in range(n):
   v[t]=b[0,t]+b[1,t]*x+b[2,t]*y+b[3,t]*z
   mx=max(mx,v[t])
  d=0.
  for t in range(n):
   v[t]=np.exp(v[t]-mx);d+=v[t]
  a+=M[j]*(mx+np.log(d))
  for t in range(n):
   h=M[j]*v[t]/d
   g[0,t]+=h;g[1,t]+=x*h;g[2,t]+=y*h;g[3,t]+=z*h
 return a,g
def grid(k):
 if k==11:x,w=roots_hermitenorm(k)
 else:x=np.linspace(-7,7,k);w=np.exp(-x*x/2)
 g,h=np.repeat(x,k),np.tile(x,k)
 return x,np.vstack([g*0+1,g,h,g*h]),np.log(np.outer(w,w).ravel())+(g*g+h*h)/2
def prior(B,r,l):
 a=l-(B[1]**2+B[2]**2-2*r*B[3])/(2*(1-r*r))
 return a-logsumexp(a)
def setup(u,mode,start):
 F=Fit(u,0,141);p=np.load(get(u,0,141))['p'];bs=[];bounds=[];mats=[];sidx=[];rho=0
 rng=np.random.default_rng(20260828+100*(u-1)+start)
 for i,(s,h) in enumerate(F.states):
  j=3*i;L=len(s);sidx.append(s-1)
  a,c,d=[p[z].copy() for z in F.slices[j:j+3]]
  lo=np.zeros(7)
  if mode==3:lo[3:][d<=1e-6]=-np.inf
  if mode==4 and min(d)<=1e-6:lo[3:]=-np.inf
  if mode==5:lo[:]=-np.inf
  if mode==6 and i==(13 if u==1 else 1):lo[3:][d<=1e-6]=-np.inf
  if mode>=3 and start:
   a+=rng.normal(0,.05,L);a-=a.mean()
   c+=np.diff(rng.normal(0,.05,4));d+=np.diff(rng.normal(0,.05,5))
  if mode<3 and not start:
   cnt=np.bincount(F.X[:,i],minlength=L);a=.01*(cnt-cnt.mean())/max(1,cnt.std(ddof=1));c[:]=.5;d[:]=.5
  else:rho=p[-1]
  ext=[0.] if mode==1 else [1.]*3 if mode==2 else []
  bs.append(np.r_[a[:-1],np.maximum(lo,np.r_[c,d]),ext])
  bounds.append([(None,None)]*(L-1)+[(None if v<0 else 0,None) for v in lo]+[(0 if mode==2 else None,None)]*len(ext))
  mats.append((np.vstack((np.eye(L-1),-np.ones(L-1))),F.F[j+1],F.F[j+2]))
 return F,bs,bounds,mats,sidx,rho
def run(u,mode,start):
 F,bs,bounds,mats,sidx,rho=setup(u,mode,start);w=0.
 if start==2 and mode==2:
  assert mode==2
  old=np.load('interactions/'+('12rr' if u==1 else '22br')+'.npz')['p']
  ind=F.slices[-1].stop
  rho=old[ind]
  for i,(a,c,d) in enumerate(zip(F.slices[::3],F.slices[1::3],F.slices[2::3])):
   v=old[a];bs[i]=np.r_[(v-v.mean())[:-1],old[c],old[d],old[ind+1+i*3:ind+4+i*3]]
 def coeff(i,t,w):
  l=F.size[i]-1;A,C,D=mats[i]
  a=A@t[:l];c=C@t[l:l+3];d=D@t[l+3:l+7]
  if mode==2:d=d*np.r_[1,t[-3:]][sidx[i]]
  return np.stack([a,c,d,c*d*(w if mode==0 else t[-1] if mode==1 else 0.)])
 def full(i,t):
  l=F.size[i]-1;v=[mats[i][0]@t[:l]]
  for r in [t[l:l+3],t[l+3:l+7]]:
   a=np.cumsum(np.r_[0,r]);v.append(a-a.mean())
  return np.concatenate(v+[t[l+7:]])
 def E():
  A=[];W=prior(B,rho,lp)
  for i,t in enumerate(bs):
   b=coeff(i,t,w);A.append(b);W-=logsumexp(b.T@B,axis=0)
  co=F.O@np.hstack(A).T
  ll,e,M=integrate(co,x,x,W.reshape(len(x),-1))
  return ll,e,M.ravel()
 options=dict(maxiter=100,maxfun=300,ftol=1e-10,gtol=1e-5)
 for k,n in [(11,30),(141,500)]:
  x,B,lp=grid(k)
  for it in range(1,n+1):
   ll,e,M=E();obs=e.T@F.O
   assert abs(M.sum()-917)<1e-6
   r=_update_cov_from_posterior(M[:,None],B[1],B[2],917)
   change=abs(r-rho);rho=r
   def Q(i,t,W):
    b=coeff(i,t,W);a,g=obj(B,M,b,np.ascontiguousarray(obs[:,F.idx[i]:F.idx[i+1]]))
    l=F.size[i]-1;A,C,D=mats[i];extra=[];gw=0
    if mode in [0,1]:
     gw=g[3]@(b[1]*b[2]);h=W if mode==0 else t[-1]
     g[1]+=h*b[2]*g[3];g[2]+=h*b[1]*g[3]
     if mode==1:extra=[gw]
    if mode==2:
     extra=np.bincount(sidx[i],g[2]*(D@t[l+3:l+7]),minlength=4)[1:]
     g[2]*=np.r_[1,t[-3:]][sidx[i]]
    return a,np.concatenate([A.T@g[0],C.T@g[1],D.T@g[2],extra]),gw
   for i,t in enumerate(bs):
    f=lambda v:Q(i,v,w)[:2]
    if it==1:
     v=np.linspace(.05,.3,len(t));assert abs((f(t+1e-5*v)[0]-f(t-1e-5*v)[0])/2e-5-f(t)[1]@v)<.001
    res=minimize(f,t,jac=True,bounds=bounds[i],method='L-BFGS-B',options=options)
    bs[i]=res.x;change=max(change,abs(full(i,res.x)-full(i,t)).max())
   if mode==0:
    def joint(v):
     a,g=0.,0.
     for i,t in enumerate(bs):
      f,_,h=Q(i,t,v[0]);a+=f;g+=h
     return a,np.array([g])
    nw=minimize(joint,[w],method='L-BFGS-B',jac=True,options=options).x[0]
    change=max(change,abs(nw-w));w=nw
   print(k,it,-2*ll,change,rho,flush=True)
   if k==141 and change<1e-4:break
 ll,e,M=E();p=[];ext=[]
 for i,t in enumerate(bs):
  a=full(i,t);l=F.size[i];p.extend(np.r_[a[:l],t[l-1:l+6]]);ext.extend(a[l+9:])
 p=np.r_[p,rho,[w] if mode==0 else ext]
 if mode<3:D,Y,*_=Ext(u,mode,141).obj(p,True)
 else:
  z,Y,*_=F.func(p,True);D=-2*z
 print('check',D,-2*ll,abs(Y-e[:,1:3]).max())
 assert abs(D+2*ll)<1e-5 and abs(Y-e[:,1:3]).max()<1e-5
 np.savez(f'emout/{u}{mode}{start}',p=p,D=D,ll=ll,E=Y,success=change<1e-4,change=change,nit=it)
if __name__=='__main__':
 for s in sys.argv[1:]:
  if not Path('emout/'+s+'.npz').exists():
   sys.stdout=open('logs/ex'+s,'w',buffering=1)
   run(*map(int,s))
