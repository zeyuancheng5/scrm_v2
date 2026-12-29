exec(open('summary.py').read().split('rows=[]')[0])
from scipy.stats import ttest_ind
D=Path('paired893');rows=[]
for u in [1,2]:
 F,p=params(u);s,r=obs(F)
 if u==1:g=(s==1).all(1)
 else:
  assert np.array_equal(excluded,g&~(s==1).all(1))
  y=s.mean(1);print(y[excluded].mean(),y[~excluded].mean(),ttest_ind(y[excluded],y[~excluded],equal_var=False))
 for m in range(5):
  F,p=params(u,m)
  z=np.load(D/f'em{u}{m}.npz' if m else (D/'u2.npz' if u==2 else get(3,0,141)))
  assert z['success']
  for n,a in [(917,p),(893,z['p'])]:
   if n==893:F.X=F.X[~excluded];F.O=F.O[~excluded];F.N=n
   ll,e,P,w=F.func(a,True)
   if n==893:assert abs(ll-z['ll'])<1e-4
   fit=abs_fit(F.X,[v.T for v in P],w,*channels(F),range(len(P)),load(u)[0]['state_design'])
   q=F.q
   row=dict(unit=u,N=n,model=models[m],D=-2*ll,A=-2*ll+2*q,B=-2*ll+np.log(n)*q,C=-2*ll+(1+np.log(n))*q,mae=fit['cat_mae_x1e3'],sr=fit['SRMSR_joint'])
   if not m:
    l,b=inc(F,a,1),inc(F,a,2)
    row.update(first=l[:,0].mean(),s=l.sum(1).mean(),r=b.sum(1).mean(),rho=a[-1])
    if u==1:print(n,np.round(l[:,0],2),np.delete(b,7,0).sum(1).mean())
   rows.append(row)
df=pd.DataFrame(rows);df.to_csv(D/'comparison.csv',index=False)
print(df.query('N==893').round(4).to_string(index=False))
