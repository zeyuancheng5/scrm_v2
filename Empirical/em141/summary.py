from model import *
import ast,pandas as pd
from scipy.special import softmax
from scipy.stats import ttest_ind,chi2
code=Path('../code/run_unit1_sensitivity_full_suite.py').read_text()
exec(ast.get_source_segment(code,next(v for v in ast.parse(code).body if getattr(v,'name',None)=='abs_fit')))
def params(u,m=0,k=141,f=0):
 F=Fit(u,m,211 if m==3 else k,f)
 if k!=-31:return F,np.load(get(u,m,211 if m==3 else k,f))['p']
 if u==2:return F,F.init
 z=np.load(f'../../review_checks/refits/{F.N}_31.npz');v=[]
 for i,L in enumerate(F.size):
  b=z[f'arr_{i}'];v.extend([*b[:L],*np.diff(b[L:L+4]),*np.diff(b[-5:])])
 return F,np.r_[v,float(z['rho'])]
def info(b,x,y):
 a=c=d=0
 for B in b:
  P=softmax(B.T@np.array([np.ones_like(x),x,y]),axis=0);l,r=B[1:]
  a+=l**2@P-(l@P)**2;c+=r**2@P-(r@P)**2;d+=(l*r)@P-(l@P)*(r@P)
 return a-d*d/c,c-d*d/a,abs(d)/np.sqrt(a*c),a*c-d*d
def obs(F):
 return [np.array([v[x] for v,x in zip(V,F.X.T)]).T for V in channels(F)]
def channels(F):return [[s for s,h in F.states],[2*h-s for s,h in F.states]]
def inc(F,p,d):return np.array([p[z] for z in F.slices[d::3]])
def cor(a,b):return np.corrcoef(a,b)[0,1]
def pairs(X):return np.corrcoef(X.T)[np.triu_indices(X.shape[1],1)]
rows=[];scores={};quints=[]
for u in [1,2,3]:
 j=load(u)[0];M=np.array(j['m_design'])
 for m,f,k in ([(0,0,141)] if u==3 else [(m,f,141) for m in range(5) for f in range(1+(m<3))]):
  F,p=params(u,m,k,f);ll,e,P,w=F.func(p,True);b=F.beta(p);S,R=obs(F)
  fit=abs_fit(F.X,[a.T for a in P],w,*channels(F),list(range(len(M))),j['state_design'])
  row=dict(u=u,m=m,f=f,k=k,q=F.q,D=-2*ll,A=-2*ll+2*F.q,B=-2*ll+np.log(F.N)*F.q,rho=p[-1] if F.free else 0,mae=fit['cat_mae_x1e3'],sr=fit['SRMSR_joint'])
  rows.append(row)
  if m==0:
   l,r=inc(F,p,1),inc(F,p,2);row.update(L=l.sum(1).mean(),Z=r.sum(1).mean(),first=l[:,0].mean())
  if k!=141:continue
  if not f:scores[u,m]=e;np.save(f"fits/eap{u}_{m}",e)
  row['check']=2*Fit(u,m,301,f).func(p)[0]-row['D']
  row['bound']=sum(abs(p)==15)
  for name,Y,V in zip('sr',[S,R],channels(F)):
   Q=pairs(Y-np.array([v@softmax(B.T@np.vstack([np.ones(len(e)),e.T]),axis=0) for v,B in zip(V,b)]).T)
   row[name]=Q.mean();row[name+'max']=max(abs(Q))
  if m or f:continue
  x=np.linspace(-4,4,8001);I=info(b,x,x*0)[0];a,c=map(np.ravel,np.meshgrid(x[2000:6001:20],x[2000:6001:20]))
  row.update(peak=max(I),loc=x[I.argmax()],det=info(b,a,c)[3].mean())
  print(u,M,S.mean(),R.mean(),pairs(S).mean(),pairs(R).mean(),(S==1).sum(),(S==1).all(1).sum(),(l<1e-6).sum(),(r<1e-6).sum(),[(l[M==v,0].mean(),l[M==v].sum(1).mean(),r[M==v].sum(1).mean()) for v in [2,3]])
  if u==3:continue
  if u==2:
   y=S.mean(1);print(y[excluded].mean(),y[~excluded].mean(),ttest_ind(y[excluded],y[~excluded],equal_var=False))
  else:assert np.array_equal(excluded,(S==1).all(1)&~(obs(Fit(2,0,141))[0]==1).all(1))
  z=R.sum(1);v=pd.Series(z).mode()[0];print('modal',v,sum(z==v),np.ptp(e[z==v],0),e[z==v].min(0),e[z==v].max(0))
  for d,(Y,V) in enumerate(zip([S,R],channels(F))):
   t,w=roots_hermitenorm(101);w/=w.sum();a=e[:,d,None]+0*t;c=p[-1]*a+np.sqrt(1-p[-1]**2)*t
   H=np.stack([np.ones_like(a),*([a,c] if not d else [c,a])]).reshape(3,-1);mu=var=0
   for v,B in zip(V,b):
    pr=softmax(B.T@H,axis=0);mu+=v@pr/len(b);var+=(v**2@pr-(v@pr)**2)/len(b)**2
   mu=mu.reshape(a.shape);var=var.reshape(a.shape);avg=mu@w
   quints.append([[np.var(Y[g].mean(1)),np.mean(var[g]@w),np.mean((mu[g]**2)@w-avg[g]**2),np.var(avg[g])] for g in np.array_split(e[:,d].argsort(),5)])
df=pd.DataFrame(rows);df.to_csv('fit.csv',index=False);np.save('quints',quints)
for u in [1,2]:
 S,R=obs(Fit(u,0,141));s=S.mean(1);r=R.mean(1)
 old=pd.read_csv('../../../results/ana/E/workbook_data/person_scores.csv');old=old[old.unit==f'Unit{u}']
 assert np.allclose(s,old.mean_s) and np.allclose(r,old.mean_r)
 print('obs,eap',cor(s,r),cor(*scores[u,0].T))
 def resid(a,b):return a-np.polyval(np.polyfit(b,a,1),b)
 for y in [*scores[u,0].T,*scores[u,1].T,scores[u,3][:,0],old['DI-2PL_theta'],old['TF-GPCM_theta']]:
  print(np.round([cor(y,s),cor(y,r),cor(resid(y,r),resid(s,r)),cor(resid(y,s),resid(r,s)),*[cor(y,v) for v in scores[u,0].T]],3))
e=Fit(1,0,141).func(params(3)[1],True)[1]
for mask in [~excluded,excluded]:
 a=scores[1,0][mask];c=e[mask];print([cor(x,y) for x,y in zip(a.T,c.T)],np.mean((a-c)**2,0)**.5,a.mean(0),c.mean(0))
