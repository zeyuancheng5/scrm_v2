from gh_probe import *
sys.path.insert(0,'../scrm_pkg')
import estimators.scrm_r.fit as mod
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
def nodes(cov,K):
 x,w=roots_hermitenorm(K);i=abs(x)<=10;x=x[i];w=w[i]/np.sqrt(2*np.pi)
 return (np.repeat(x,len(x)),np.tile(x,len(x))),np.outer(w,w).ravel()
mod.ghnodes_2d=nodes
k=int(sys.argv[1]);F=Fit(1,0,211);j=load(1)[0]
z=np.load(f'five{k}.npz')
b=[z[f'arr_{i}'] for i in range(14)]
f=fit_scrm_r_ar(917,14,j['m_design'],j['n_design'],j['state_design'],F.X,K_fine=k,est_cov=True,verbose=True,coarse_to_fine=False,params_init=b,cov_init=float(z['rho']),tol_change_fine=1e-5)
print(f['modelfit'])
np.savez(f'tight{k}',*f['params'],rho=f['cov_est'])
