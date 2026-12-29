from model import *
import re
for tag in sys.argv[1:]:
 u,m,f=map(int,tag);F=Fit(2 if u==4 else u,m,141,f)
 if u==4:F.X=F.X[~excluded];F.O=F.O[~excluded];F.N=len(F.X)
 z=np.load('raw/'+tag+'.npz')
 assert len([x for x in z.files if x.startswith('arr')])==len(F.size)
 a=[]
 for i,L in enumerate(F.size):
  v=z[f'arr_{i}'];a.extend(v[:L])
  if m==2:a.extend(v[L:])
  else:a.extend(np.r_[np.diff(v[L:L+4]),np.diff(v[L+4:])])
 if not f:a.append(float(z['rho']))
 p=np.array(a);assert p.shape==F.init.shape
 ll,E,*_=F.func(p,True)
 old=np.load('../grid211/'+str(get(F.u,m,211,f)))['p']
 print(tag,F.N,ll,p[-1],[(d,[(i+1,np.where(p[s]<1e-6)[0].tolist()) for i,s in enumerate(F.slices[d::3]) if min(p[s])<1e-6]) for d in [1,2]])
 if tag in ('100','200','300'):print('zero change',[(s,p[s],old[s]) for s in F.slices if not np.array_equal(p[s]<1e-6,old[s]<1e-6) and s.stop-s.start<=4])
 else:
  log=Path('logs/'+tag).read_text().strip().splitlines()[-1];print(log)
  assert abs(ll-float(re.search("'LogLik': ([-.0-9]+)",log)[1]))<.0001 and "'converged': True" in log
 np.savez('paired893/u2.npz' if u==4 else get(u,m,141,f),p=p,ll=ll,success=True)
 if u!=4 and not f:np.save(f'fits/eap{u}_{m}',E)
