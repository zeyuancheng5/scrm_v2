from pathlib import Path
import hashlib,numpy as np,json,itertools
Path('data').mkdir(exist_ok=True)
with open('manifest.txt','w') as out:
 for m,J,r in itertools.product([2,3,4],[500,1000,3000],range(100)):
  d=Path('../../shared/output/sim/S1/raw')/f'6-{m}/N30_P{J}/rep{r:04}'
  X=np.load(d/'response_index.npy')
  v=json.loads((d/'fit/meta.json').read_text())
  t=json.loads((d/'fit/technical.json').read_text())
  assert t['K_fine']==31 and t['max_iter_fine_used']==500 and t['itertime_coarse']==30
  def pars(q):return np.stack([np.load(d/f'param_{q}_{i}.npy') for i in range(30)])
  p=pars('true');b=pars('hat');k=m*(6-m)+6
  assert X.shape==(J,30) and X.min()>=0 and X.max()<k and np.array_equal(X,X.astype('u1'))
  assert p.shape==b.shape==(30,k+13)
  f=Path('data')/f'{m}_{J}_{r:03}.npz'
  np.savez_compressed(f,X=X.astype('u1'),truth=p,gh=b,ghok=int(v['converged']),ghD=v['neg2LL'])
  print(hashlib.sha256(f.read_bytes()).hexdigest(),f,file=out)
