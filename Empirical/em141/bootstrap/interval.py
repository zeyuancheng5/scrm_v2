from run import *
import numba as nb
@nb.njit
def project(D,K,ids,p):
 for b in range(len(D)):
  x=D[b]
  lam=np.zeros(len(ids))
  for it in range(5000):
   err=0.
   for j,i in enumerate(ids):
    h=max(-lam[j],-(x[i]+p[i])/K[i,i])
    if h!=0:
     lam[j]+=h
     err=max(err,abs(h)*K[i,i]**.5)
     for k in range(len(x)):x[k]+=K[i,k]*h
   if err<1e-9:break
  assert it<4999
 return D
if __name__=='__main__':
 B=10000
 W=np.random.default_rng(20261225).multinomial(917,np.ones(917)/917,size=B)
 np.save(root/'weights',W.astype('int16'))
 assert (W.sum(1)==917).all()
 for u in (1,2):
  for m in range(3):
   F=Fit(u,m,141);p=np.load(get(u,m,141))['p']
   z=np.load(root/f'deriv{u}{m}.npz');keep=z['keep'];K=np.linalg.inv(z['H']);q=p[keep]
   ids=np.array([i for i,b in enumerate(np.array(F.bounds)[keep]) if b[0]==0])
   D=project(np.ascontiguousarray(-(W@z['grad'])@K),K,ids,q)
   assert (D[:,ids]+q[ids]).min()>-1e-6
   rho=D[:,-1]+q[-1];assert max(abs(rho))<.98
   np.save(root/f'rho{u}{m}',rho)
   print(u,m,q[-1],rho.mean(),rho.std(),np.quantile(rho,[.025,.975]),flush=True)
