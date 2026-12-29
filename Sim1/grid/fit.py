import sys,os,time,itertools
sys.path.insert(0,'../Sim3_EQ141_fast')
import blas_guard
import ghfast as f,numpy as np
from pathlib import Path
from estimators.scrm_r.data import state_builder
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from concurrent.futures import ProcessPoolExecutor,as_completed
orig=f.rf.ghnodes_2d
def grid(cov,K):
 assert cov==0 and K in [11,71]
 if K==11:return orig(cov,K)
 w=np.exp(-f.axis**2/2);w/=w.sum()
 return (f.B[:,1],f.B[:,2]),np.outer(w,w).ravel()
f.rf.ghnodes_2d=grid
def run(task):
 m,J,r=task;path=Path(f'fits/{m}_{J}_{r:03}.npz')
 if path.exists():return
 d=Path('../../results/raw/S1/raw')/f'6-{m}/N30_P{J}/rep{r:04}'
 X=np.load(d/'response_index.npy').astype(int)
 assert X.shape==(J,30)
 t=time.time()
 z=fit_scrm_r_ar(J,30,[m]*30,[6]*30,[state_builder(m,6)]*30,X,K_coarse=11,K_fine=71,max_iter_coarse=30,max_iter_fine=500,mstep_maxiter_coarse=50,mstep_maxiter_fine=50,coarse_to_fine=True,parameter_change_only=True,est_cov=False,cov_init=0.,accelerate='none',verbose=False)
 v=z['modelfit'];p=np.array(z['params']);assert np.isfinite(p).all()
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as h:np.savez(h,p=p,D=v['-2LL'],ok=int(v['converged']),it=int(v['n_iter'])-30,change=v['last_param_change'])
 tmp.replace(path)
 return path.name,v['converged'],v['n_iter']-30,round(time.time()-t,2)
if __name__=='__main__':
 tasks=[(m,J,r) for r in range(3) for J in [500,1000,3000] for m in [2,3,4]]
 with ProcessPoolExecutor(10) as pool:
  for i,t in enumerate(as_completed([pool.submit(run,t) for t in tasks]),1): print(i,t.result(),flush=True)
