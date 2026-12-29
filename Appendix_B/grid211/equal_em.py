from gh_probe import *
sys.path.insert(0,'../scrm_pkg')
import estimators.scrm_r.fit as mod
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
def nodes(cov,K):
 if K==211:
  x=np.linspace(-7,7,K);w=np.exp(-x*x/2);w/=w.sum()
  return (np.repeat(x,K),np.tile(x,K)),np.outer(w,w).ravel()
 x,w=roots_hermitenorm(K);i=abs(x)<=10;x=x[i];w=w[i]/np.sqrt(2*np.pi)
 return (np.repeat(x,len(x)),np.tile(x,len(x))),np.outer(w,w).ravel()
mod.ghnodes_2d=nodes
k=int(sys.argv[1]);F=Fit(1,0,211);j=load(1)[0]
f=fit_scrm_r_ar(917,14,j['m_design'],j['n_design'],j['state_design'],F.X,K_fine=k,est_cov=True,verbose=True)
print(f['modelfit'])
np.savez(f'equal_em{k}',*f['params'],rho=f['cov_est'])
