from model import *
for u in [1,2]:
 for m in [1,2,3,4]:
  for j in range(5 if m<4 else 1):
   f=Path(f'emout/{u}{m+2}{j}.npz')
   z=np.load(f);assert bool(z['success']),f
   target=f'supp4/{u}{m}{j}.npz' if m<4 else f'supp4/only_item{14 if u==1 else 2}.npz'
   np.savez(target,**dict(z))
