import sys
sys.path.insert(0,'.')
from model import *
from scipy.linalg import solve
from pathlib import Path
import inspect,textwrap
root=Path('bootstrap')
# Retain the individual contributions from the same marginal likelihood.
src=textwrap.dedent(inspect.getsource(Fit.func)).replace('def func','def individual').replace('ll=(coef[:,0]+mt+mv+np.log(Z)).sum()','ll=coef[:,0]+mt+mv+np.log(Z)').replace('ll+=den-coef[ix,0]-mt[ix]-mv[ix]','ll[ix]=den')
exec(src.split('  if info:')[0].split(' if info:return')[0].rstrip()+'\n return -ll')
def calculate(u,m):
 F=Fit(u,m,141);p=np.load(get(u,m,141))['p']
 assert abs(individual(F,p).sum()-F.func(p)[0])<1e-7
 I=np.eye(len(p))*1e-5
 grad=np.array([(individual(F,p+d)-individual(F,p-d))/2e-5 for d in I]).T
 assert np.max(abs(grad.sum(0)-F.func(p)[1]))<1e-4
 H=np.array([(F.func(p+d)[1]-F.func(p-d)[1])/2e-5 for d in I]);H=(H+H.T)/2
 # remove redundant common shifts in each set of state intercepts
 keep=np.ones(len(p),bool)
 for sl in F.slices[::3]:keep[sl.stop-1]=False
 H=H[keep][:,keep];grad=grad[:,keep]
 print(u,m,'eigen',np.linalg.eigvalsh(H)[:4],flush=True)
 np.savez(root/f'deriv{u}{m}',H=H,grad=grad,keep=keep)
if __name__=='__main__':
 import concurrent.futures as cf
 with cf.ProcessPoolExecutor(6) as pool:
  jobs=[pool.submit(calculate,u,m) for u in [1,2] for m in range(3)]
  for j in jobs:j.result()
