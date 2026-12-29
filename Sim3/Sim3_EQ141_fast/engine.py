import fast
from generate import *
import time
import absfit
import estimators.scrm_r.fit as rf
import estimators.scrm_h.em as hf
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_h.fit_ar import fit_scrm_h
from estimators.scrm_r.fit_linear import fit_scrm_linear
from estimators.scrm_r.fit_nrm1d_ingrid import fit_nrm1d_ingrid
from estimators.scrm_r.fit_nrm2d_2stage import fit_nrm2d_unrestricted_2stage
funcs=[fit_scrm_r_ar,fit_scrm_h,fit_scrm_linear,fit_nrm1d_ingrid,fit_nrm2d_unrestricted_2stage]
names=['SCRM','SCRM-h','SCRM-Linear','1D-NRM','2D-NRM']
gh=rf.ghnodes_2d
seen=set()
def nodes(cov,K):
 seen.add(K)
 if K==11:return gh(cov,K)
 assert K==141 and cov==0
 x=np.linspace(-7,7,K);w=np.exp(-x*x/2);w/=w.sum()
 return (np.repeat(x,K),np.tile(x,K)),np.outer(w,w).ravel()
rf.ghnodes_2d=hf.ghnodes_2d=absfit.ghnodes_2d=nodes
def fit(job,cap):
 u,g,r,m=job;t=truth[f'{u}_{g}'];start=time.monotonic()
 X=np.load(f'data/{u}_{g}.npy',mmap_mode='r')[r].astype(np.int64)
 K=141
 seen.clear()
 kw=dict(K_fine=K,K_coarse=11,coarse_to_fine=m!=3,max_iter_coarse=30,max_iter_fine=cap,tol_nll=0.,parameter_change_only=True,accelerate='none',verbose=False)
 if m!=3:kw.update(est_cov=m<3,cov_init=0.)
 if m==4 and cap==1000:kw['max_iter_fine']=3000
 import scipy.special as sp
 orig=sp.roots_hermitenorm,absfit.roots_hermitenorm
 def equally_spaced(n):
  assert n==141
  x=np.linspace(-7,7,n);w=np.exp(-x*x/2)
  return x,w/w.sum()*np.sqrt(2*np.pi)
 if m==3:
  sp.roots_hermitenorm=equally_spaced
  absfit._GRID1D_CACHE[141]=equally_spaced(141)[0],equally_spaced(141)[1]/np.sqrt(2*np.pi)
 try:a=funcs[m](1000,X.shape[1],t['m'],t['n'],t['states'],X,**kw)
 finally:sp.roots_hermitenorm,absfit.roots_hermitenorm=orig
 if m!=3:assert seen=={11,141},seen
 f=a['modelfit'];rho=float(a.get('cov_est',0))
 q=int(f['param_count']);D=float(f['-2LL']);fine=int(f['n_iter'])-(0 if m==3 else 30)
 assert 0<fine<=kw['max_iter_fine'] and q==truth[f'{u}_{m}']['q'],(fine,q)
 af=absfit.evaluate_model_absfit(names[m] if m!=4 else '2D-NRM(unr)',a['specs'],a['params'],rho,X,t['states'],K_nodes=K)
 if abs(af['neg2LL_recheck']-D)>1e-4:
  raise ArithmeticError(('Independent likelihood check failed',job,D,af['neg2LL_recheck']))
 rec=dict(unit=u,gen=names[g],rep=r,model=names[m],cap=kw['max_iter_fine'],ok=int(f['converged']),fine=fine,reason=str(f.get('stop_reason','')),rho=rho,q=q,D=D,AIC=D+2*q,BIC=D+np.log(1000)*q,CAIC=D+(np.log(1000)+1)*q,seconds=round(time.monotonic()-start,2),**af)
 json.dumps(rec,allow_nan=False)
 return rec,a['params']
