import re,numpy as np
from pathlib import Path
for k in (141,211):
 for u in (1,2):
  for m in (1,2):
   t=f'{u}{m}0';root=Path(f'../em{k}');path=root/'raw'/(t+'.npz')
   if not path.exists():continue
   a=(root/'logs'/t).read_text().strip().splitlines()[-1]
   assert "'converged': True" in a
   np.savez(f'grid_s4/{u}_{m}_{k}.npz',**np.load(path),ll=float(re.search("'LogLik': ([-.0-9]+)",a)[1]),nit=int(re.search("'n_iter': ([0-9]+)",a)[1]),ok=True)
