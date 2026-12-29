import sys,os,time,itertools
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
import hashlib,random,fcntl
DEFAULT_WORKERS=10
def check():
 files={Path(s.split()[1]):s.split()[0] for s in Path('manifest.txt').read_text().splitlines()}
 assert set(files)=={Path(f'data/{m}_{J}_{r:03}.npz') for m,J,r in itertools.product([2,3,4],[500,1000,3000],range(100))}
 for p,h in files.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
 assert f.K==5041 and np.allclose(np.diff(f.axis),.2)
 print('Verified 900 original datasets, Fast GH11 x 30 -> EQ71 x <=500, M-step 50/50, rho=0')
 return sorted(files)
def run(task):
 file,root=task
 m,J,r=map(int,file.stem.split('_'));path=root/file.name
 with np.load(file) as a:X=a['X'].astype(int)
 assert X.shape==(J,30)
 t=time.time()
 z=fit_scrm_r_ar(J,30,[m]*30,[6]*30,[state_builder(m,6)]*30,X,K_coarse=11,K_fine=71,max_iter_coarse=30,max_iter_fine=500,mstep_maxiter_coarse=50,mstep_maxiter_fine=50,coarse_to_fine=True,parameter_change_only=True,est_cov=False,cov_init=0.,accelerate='none',verbose=False)
 v=z['modelfit'];p=np.array(z['params']);E=np.array([z['theta_s'].ravel(),z['theta_h'].ravel()])
 it=int(v['n_iter'])-30;ok=int(v['converged']);change=float(v['last_param_change'])
 assert 0<it<=500 and ok==(change<1e-4) and np.isfinite([v['-2LL'],change]).all()
 assert E.shape==(2,J) and p.shape==(30,m*(6-m)+19) and np.isfinite(p).all() and np.isfinite(E).all()
 tmp=path.with_suffix('.tmp');sec=time.time()-t
 with tmp.open('wb') as h:np.savez_compressed(h,p=p,E=E,D=v['-2LL'],ok=ok,it=it,change=change,sec=sec)
 tmp.replace(path)
 return f'{file.stem} fine={it} ok={ok} seconds={sec:.1f}'
if __name__=='__main__':
 mode=sys.argv[1]
 arg=sys.argv[2] if len(sys.argv)>2 else str(DEFAULT_WORKERS)
 if not arg.isdecimal() or int(arg)<1:sys.exit('Expected a positive worker count')
 requested=int(arg)
 assert mode in ['check','smoke','run','status','summary']
 files=check()
 if mode=='check':
  print('Requested workers:',requested,'threads per worker: 1');sys.exit()
 root=Path('smoke' if mode=='smoke' else 'output');root.mkdir(exist_ok=True)
 if mode=='status':
  paths=list(root.glob('*.npz'));print('finished',len(paths),'/900 converged',sum(int(np.load(p)['ok']) for p in paths));sys.exit()
 lock=open('.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if mode=='smoke':files=[Path('data/2_500_000.npz'),Path('data/3_500_000.npz')]
 todo=[p for p in files if mode=='smoke' or not (root/p.name).exists()]
 random.Random(71).shuffle(todo)
 if mode!='summary' and todo:
  workers=min(requested,len(todo));print('workers',workers,'threads per worker 1')
  with ProcessPoolExecutor(workers) as pool:
   for i,t in enumerate(as_completed([pool.submit(run,(p,root)) for p in todo]),len(files)-len(todo)+1):
    print(f'{i}/{len(files)}',t.result())
 if mode!='smoke':
  from report import report
  report(files,root)
