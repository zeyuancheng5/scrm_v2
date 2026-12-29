from model import *
u,m=map(int,sys.argv[1:]);k=211 if m==3 else 141
F=Fit(u,m,k);F.X=F.X[~excluded];F.O=F.O[~excluded];F.N=len(F.X)
p=np.load(get(u,m,k))['p']
p=F.run(f'paired893/refit{u}{m}.npz',p)
