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
import pandas as pd
m=int(sys.argv[1]) if len(sys.argv)>1 else 0
D=Path('joint141')/['','h','linear'][m]
D.mkdir(exist_ok=True)
A,B=load(1),load(2)
df=pd.read_csv('../../../results/ana/E/workbook_data/person_scores.csv')
for i,(_,X,S) in enumerate([A,B],1):
 d=df[df.unit=='Unit'+str(i)]
 assert np.array_equal(d.person,np.arange(1,918))
 for h,n in enumerate(['mean_s','mean_h']):assert np.allclose(np.array([s[h,z] for s,z in zip(S,X.T)]).mean(0),d[n])
X=np.c_[A[1],B[1]]
assert X.shape==(917,24)
opts=dict(mstep_maxiter=100) if m==1 else dict(mstep_maxiter_coarse=100,mstep_maxiter_fine=100)
f=[fit_scrm_r_ar,fit_scrm_h,fit_scrm_linear][m](917,24,*[A[0][n]+B[0][n] for n in ['m_design','n_design','state_design']],X,K_fine=141,est_cov=True,max_iter_fine=1000,max_iter_single=1000,verbose=True,**opts)
print(f['modelfit'],f['cov_est'],f.keys())
np.savez(D/'params.npz',*f['params'],rho=f['cov_est'])
