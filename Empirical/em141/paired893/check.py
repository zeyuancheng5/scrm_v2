import sys
sys.path.insert(0,'.')
exec(open('summary.py').read().split('rows=[]')[0])
F,p=params(2);S,R=obs(F)
assert np.array_equal(excluded,(obs(params(1)[0])[0]==1).all(1)&~(S==1).all(1))
F.X=F.X[~excluded];F.O=F.O[~excluded];F.N=len(F.X)
print(F.N,F.O.sum(0).min())
path=Path('paired893/u2.npz')
assert path.exists()
z=np.load(path);assert z['success']
q=z['p'];G=Fit(2,0,301);G.X=F.X;G.N=F.N;G.O=F.O
print('301',2*G.func(q)[0]+2*z['ll'])
for u in [1,2]:
 A,b=params(u);s,r=obs(A);e=A.func(b,True)[1]
 for n,k,a in [(917,np.ones(917,bool),b),(893,~excluded,q if u==2 else params(3)[1])]:
  X=np.linspace(-4,4,8001);I=info(A.beta(a),X,X*0)[0]
  h=A.func(a,True)[1]
  print(u,n,np.round([s[k].mean(),r[k].mean(),pairs(s[k]).mean(),pairs(r[k]).mean(),a[-1],inc(A,a,1)[:,0].mean(),inc(A,a,1).sum(1).mean(),np.delete(inc(A,a,2),[7] if u==1 else [],0).sum(1).mean(),I.max(),X[I.argmax()],I[4000],*[cor(c,d) for c,d in zip(e[k].T,h[k].T)]],5))
