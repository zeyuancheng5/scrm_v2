from gh_probe import *
for path in sorted(Path('.').glob('gh_em_*_*.npz')):
 u,k=map(int,path.stem.split('_')[-2:]);v=2 if u==4 else u
 z=np.load(path);p=np.load('paired893/u2.npz' if u==4 else get(v,0,211))['p']
 F=Fit(v,0,211);G=Fit(v,0,-k)
 if u==4:
  for A in [F,G]:A.O=A.O[~excluded];A.X=A.X[~excluded];A.N=893
 w=[]
 for i,L in enumerate(F.size):
  a=z[f'arr_{i}'];w.extend([*a[:L],*np.diff(a[L:L+4]),*np.diff(a[L+4:])])
 q=np.r_[w,z['rho']]
 a,b=F.func(p,True)[:2];c,d=G.func(q,True)[:2]
 print(u,k,-2*c,2*(a-c),q[-1],abs(b-d).max())
