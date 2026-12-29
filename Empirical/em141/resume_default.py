from extensions import *
u=int(sys.argv[1]);F=Fit(u,4,141);p=np.load('../grid211/'+str(get(u,4,211)))['p']
name="extra"
if len(sys.argv)>2:
 from estimators.scrm_r.models_nrm2d import make_nrm2d_unrestricted_specs
 j=load(u)[0];name="default";specs=make_nrm2d_unrestricted_specs(j["m_design"],j["n_design"],j["state_design"])
 p=np.concatenate([s.build_freemap().extract(s.init_param(F.X[:,i])) for i,s in enumerate(specs)])
def coeff(i,t):
 a,c,d=F.F[i*3:i*3+3];return np.stack([a@t[:a.shape[1]],c@t[a.shape[1]:2*a.shape[1]],d@t[2*a.shape[1]:],np.zeros(len(a))])
p=np.load(f'raw/default{u}.npz')['p'];name='defaultcont'
bs=[p[a.start:d.stop] for a,d in zip(F.slices[::3],F.slices[2::3])]
def E():
 A=[];W=prior(B,0,lp)
 for i,t in enumerate(bs):
  b=coeff(i,t);A.append(b);W-=logsumexp(b.T@B,axis=0)
 co=F.O@np.hstack(A).T
 ll,e,M=integrate(co,x,x,W.reshape(len(x),-1))
 return ll,e,M.ravel()
for k,n in [(141,500)]:
 x,B,lp=grid(k)
 for it in range(1,n+1):
  ll,e,M=E();obs=e.T@F.O;change=0
  for i,t in enumerate(bs):
   stats=np.ascontiguousarray(obs[:,F.idx[i]:F.idx[i+1]])
   def q(v):
    val,g=obj(B,M,coeff(i,v),stats)
    return val,np.concatenate([g[j]@F.F[3*i+j] for j in range(3)])
   fit=minimize(q,t,jac=True,method='L-BFGS-B',bounds=[(-15,15)]*len(t),options=dict(maxiter=100,maxfun=300,ftol=1e-10,gtol=1e-5))
   bs[i]=fit.x;change=max(change,abs(coeff(i,t)-coeff(i,fit.x)).max())
  print(u,k,it,-2*ll,change,flush=True)
  if k==141 and change<1e-4:break
ll,e,M=E();p=np.concatenate(bs)
a,y,*_=F.func(p,True);assert abs(ll-a)<1e-5 and abs(e[:,1:3]-y).max()<1e-5
np.savez(f'raw/{name}{u}',p=p,ll=ll,success=change<1e-4,nit=it)
