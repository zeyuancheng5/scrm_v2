from pathlib import Path
import numpy as np,json,hashlib
from scipy.special import softmax
truth=json.load(open('truth.json'))
def generate(u,g,r):
 t=truth[f'{u}_{g}']
 rng=np.random.default_rng([20261227,u,g,r])
 z=rng.standard_normal((2,1000));rho=t['rho']
 z[1]=rho*z[0]+np.sqrt(1-rho*rho)*z[1]
 B=np.vstack([np.ones(1000),z]);X=[]
 for a in t['beta']:
  p=softmax(np.array(a).T@B,axis=0)
  X.append((rng.random(1000)>p.cumsum(0)[:-1]).sum(0))
 return np.array(X,dtype=np.int8).T.copy()
if __name__=='__main__':
 Path('data').mkdir(exist_ok=True)
 for u in [1,2]:
  for g in range(5):
   np.save(f'data/{u}_{g}',np.stack([generate(u,g,r) for r in range(100)]))
