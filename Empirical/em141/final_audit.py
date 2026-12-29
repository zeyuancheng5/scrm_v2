from pathlib import Path
import numpy as np,csv
root=Path('../../../manuscript')
assert (root/'261219_SCRM.tex').read_bytes()==Path('candidate.tex').read_bytes()
fig=list(Path('trialfigs').glob('*.pdf'));assert len(fig)==9
for f in fig:assert f.read_bytes()==(root/'materials'/f.name).read_bytes()
with open('final_starts.csv','w') as h:
 w=csv.writer(h);w.writerow(['unit','model','start','iterations_fine','converged','D','file'])
 for u in [1,2]:
  for name in ['defaultcont',('continued' if u==2 else 'extra')]:
   f=f'raw/{name}{u}.npz';z=np.load(f)
   w.writerow([u,'2D-NRM',name,int(z['nit'])+(500 if 'cont' in name else 0),bool(z['success']),-2*float(z['ll']),f])
   if z['success']:assert np.array_equal(np.load(f'fits/{u}_4_141_0.npz')['p'],z['p'])
  for m in range(3):
   vals=[]
   for i in range(2+(m==2)):
    tag=f'{u}{m}{i}';ext=tag=='221'
    f='emout/'+('cont' if ext else '')+tag+'.npz';z=np.load(f)
    w.writerow([u,['common','item','modulation'][m],i,int(z['nit'])+500*ext,bool(z['success']),float(z['D']),f])
    if z['success']:vals.append(float(z['D']))
   assert abs(min(vals)-np.loadtxt('interactions/count_fit.csv',delimiter=',')[(u-1)*7+m+1,1])<1e-6
