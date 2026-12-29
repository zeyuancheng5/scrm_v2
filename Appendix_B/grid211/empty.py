exec(open('summary.py').read().split('rows=[]')[0])
F,p=params(1);a=F.func(p,True)[1]
for u in [1,3]:
 for k in [-31,-61,-81,-101,141,251,211]:
  G,q=params(u,0,k);print(u,k,np.delete(inc(G,q,2).sum(1),7).mean())
print(inc(F,p,2)[7])
for v in [0,inc(F,p,2)[7,0],None]:
 G,q=params(3)
 if v is not None:q[G.slices[23].start]=v
 q[G.slices[21].start]=-40
 e=F.func(q,True)[1];print(v,G.func(q)[0]*2)
 for mask in [~excluded,excluded]:
  print(e[mask].mean(0),np.mean((e[mask]-a[mask])**2,0)**.5,[cor(x,y) for x,y in zip(a[mask].T,e[mask].T)])
