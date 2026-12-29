from model import *
from concurrent.futures import ProcessPoolExecutor
def job(arg):
 u,m,f=arg
 F=Fit(u,m,211,f)
 assert len(F.t)==211 and len(F.v)==(1 if m==3 else 211) and F.t[105]==0
 start=np.load(Path('../final')/get(u,m,211,f))['p']
 p=F.run(get(u,m,211,f),start)
 if m==0 and not f:Fit(u,m,251).run(get(u,m,251),p)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:list(pool.map(job,[(u,m,f) for u in [1,2,3] for m in range(5) for f in range(1+(m<3))]))
