"""Optional restricted-data pass. No response rows or examinee scores are exported.
Input: one zero-based state-index matrix per unit (rows aligned across units).
"""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
from scipy.special import softmax
root=Path(__file__).resolve().parents[1]
def reduce_data(X,params,out):
 S=[]; R=[]; scores=[]; moments=[]; obs=[]; bins=[]; groups=[]
 for u,T in enumerate(X,1):
  items=params[f'{u}_917']['items']
  states=[np.asarray(i['states']) for i in items]
  s,h=np.array([a[t] for a,t in zip(states,T.T)]).T
  S.append(s);R.append(2*h-s)
  for c,M in [('s',s),('r',2*h-s)]:
   obs.append([u,c,M.mean(),M.mean(0).std(ddof=1),np.corrcoef(M.T)[np.triu_indices(M.shape[1],1)].mean(),np.corrcoef(s.mean(1),R[-1].mean(1))[0,1]])
 mask=(S[0]==1).all(1)&(S[1]>1).any(1)
 assert mask.sum()==24
 for u,T in enumerate(X,1):
  for n in (917,893):
   v=params[f'{u}_{n}'];r=v['rho'];x=np.linspace(-7,7,141)
   a,b=np.meshgrid(x,x,indexing='ij');z=np.c_[a.ravel(),b.ravel()]
   logprior=-.5*(a*a+b*b-2*r*a*b).ravel()/(1-r*r)
   from scipy.special import log_softmax
   L=[log_softmax(np.c_[np.ones(len(z)),z]@np.asarray(it['beta']),axis=1).T for it in v['items']]
   Y=T if n==917 else T[~mask]; V=np.c_[z,z*z]
   m=np.vstack([softmax(logprior+sum(p[t] for p,t in zip(L,C.T)),axis=1)@V for C in np.array_split(Y,40)])
   for j in range(2):
    moments.append([u,n,['phi','theta'][j],m[:,j].var(ddof=1),np.mean(m[:,j+2]-m[:,j]**2)])
   if n==917:scores.append(m[:,:2])
  for flag in [True,False]:
   x=S[u-1][mask==flag].mean(1)
   groups.append([u,flag,len(x),x.mean(),x.std(ddof=1)])
 out.mkdir(exist_ok=True,parents=True)
 def save(name,rows,names):pd.DataFrame(rows,columns=names.split()).to_csv(out/(name+'.csv'),index=False)
 save('moments',moments,'unit J dimension eap_var mean_posterior_var')
 save('observed',obs,'unit channel M SD within r_mean_sr')
 save('selection',groups,'unit excluded n mean sd')
 z=np.column_stack(scores)
 np.savetxt(out/'correlations.csv',np.corrcoef(z.T),delimiter=',',comments='',header='phi1,theta1,phi2,theta2')
 # Publish only unlinked bivariate frequency bins, pooling sparse cells.
 for a,b in [(0,1),(2,3),(0,2),(1,3)]:
  c,e,_=np.histogram2d(z[:,a],z[:,b],bins=np.linspace(-5,5,26))
  for i,j in zip(*np.where(c>=5)):bins.append([a,b,e[i]+.2,e[j]+.2,int(c[i,j])])
 save('density',bins,'x y center_x center_y count')
if __name__=='__main__':
 reduce_data([np.loadtxt(p,dtype=int,delimiter=',') for p in sys.argv[1:3]],json.loads((root/'Empirical/results/calibration.json').read_text()),root/'private_output')
