from gh_probe import *
sys.path.insert(0,'../scrm_pkg')
import estimators.scrm_r.fit as mod
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
def nodes(cov,K):
 x,w=roots_hermitenorm(K);i=abs(x)<=10;x=x[i];w=w[i]/np.sqrt(2*np.pi)
 return (np.repeat(x,len(x)),np.tile(x,len(x))),np.outer(w,w).ravel()
mod.ghnodes_2d=nodes
for u,k in [(1,2201),(3,401),(2,401),(4,401),(1,1501),(1,2601)]:
 v=2 if u==4 else u
 F=Fit(v,0,211);j=load(v)[0]
 if u==4:F.O=F.O[~excluded];F.X=F.X[~excluded];F.N=893
 p=np.load('paired893/u2.npz' if u==4 else get(v,0,211))['p']
 def levels(x):
  a=np.cumsum(np.r_[0,x]);return a-a.mean()
 b=[np.r_[center(L)@p[a],levels(p[c]),levels(p[d])] for L,a,c,d in zip(F.size,*[F.slices[i::3] for i in range(3)])]
 f=fit_scrm_r_ar(F.N,len(b),j['m_design'],j['n_design'],j['state_design'],F.X,K_fine=k,coarse_to_fine=False,max_iter_single=15,protect_fine=0,params_init=b,cov_init=p[-1],est_cov=True)
 print(u,k,f['modelfit'],f['cov_est']-p[-1],max(abs(x-y).max() for x,y in zip(b,f['params'])),flush=True)
 np.savez(f'gh_em_{u}_{k}',*f['params'],rho=f['cov_est'])
