import sys
sys.path.insert(0,'.')
from gh_probe import *
sys.path.insert(0,'../scrm_pkg')
import estimators.scrm_r.fit as mod
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
def nodes(cov,K):
 if K!=11 and k>0:
  x=np.linspace(-7,7,K);w=np.exp(-x*x/2);w/=w.sum()
 else:
  x,w=roots_hermitenorm(K);i=abs(x)<=10;x=x[i];w=w[i]/np.sqrt(2*np.pi)
 return (np.repeat(x,len(x)),np.tile(x,len(x))),np.outer(w,w).ravel()
mod.ghnodes_2d=nodes
from estimators.scrm_r.fit_linear import fit_scrm_linear
from estimators.scrm_h.fit_ar import fit_scrm_h
import estimators.scrm_h.em as hm
mod.ghnodes_2d=hm.ghnodes_2d=nodes
u,m,k=map(int,sys.argv[1:])
assert k in (71,-71,-211,281,211,141,101,-31,-61,-101,-141)
path=Path(f'grid_s4/{u}_{m}_{k}.npz')
if path.exists():quit()
sys.stdout=open(path.with_suffix('.log'),'w',buffering=1)
F=Fit(u,0,141);j=load(u)[0]
f=[fit_scrm_r_ar,fit_scrm_h,fit_scrm_linear][m](F.N,len(F.size),j['m_design'],j['n_design'],j['state_design'],F.X,K_fine=abs(k),max_iter_fine=1000,est_cov=True,verbose=True)
a=f['modelfit'];print(a)
np.savez(path,*f['params'],rho=f['cov_est'],ll=a['LogLik'],ok=a['converged'],nit=a['n_iter'])
