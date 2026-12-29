import sys
sys.path.insert(0,'.')
from gh_probe import *
sys.path.insert(0,'../../shared')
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
k=141
mod.ghnodes_2d=hm.ghnodes_2d=nodes
for tag in sys.argv[1:]:
 u,m,fix=map(int,tag);F=Fit(2 if u==4 else u,0,141);j=load(F.u)[0]
 if u==4:F.X=F.X[~excluded];F.N=len(F.X)
 sys.stdout=open('logs/'+tag,'w',buffering=1)
 f=[fit_scrm_r_ar,fit_scrm_h,fit_scrm_linear][m](F.N,len(F.size),j['m_design'],j['n_design'],j['state_design'],F.X,K_fine=141,est_cov=not fix,verbose=True)
 print(f['modelfit'],f['cov_est'])
 np.savez('raw/'+tag,*f['params'],rho=f['cov_est'])
