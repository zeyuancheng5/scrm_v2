exec(open('summary.py').read().split('rows=[]')[0])
rows=[]
for u in (1,2):
 for m in range(5):
  F,p=params(u,m);e=F.func(p,True)[1];b=F.beta(p)
  assert F.N==917
  for name,Y,V in zip('sr',obs(F),channels(F)):
   Q=pairs(Y-np.array([v@softmax(B.T@np.vstack([np.ones(len(e)),e.T]),axis=0) for v,B in zip(V,b)]).T)
   ix=np.triu_indices(len(b),1);a=Q-Q.mean()
   assert len(Q)==(91 if u==1 else 45) and abs(a.mean())<1e-12
   for i,j,q,v in zip(*ix,Q,a):rows.append([u,models[m].split('_')[0],name,i+1,j+1,q,Q.mean(),v])
df=pd.DataFrame(rows,columns='unit model channel i j raw mean adjusted'.split())
df.to_csv('adjusted_q3.csv',index=False)
