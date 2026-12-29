exec(open('summary.py').read().split('rows=[]')[0])
df=pd.read_csv('fit.csv')
rng=np.random.default_rng(917)
for t in df.query('k==211').itertuples():
 z=np.load(get(t.u,t.m,211,t.f));assert z['success']
 F,p=params(t.u,t.m,211,t.f);v=rng.normal(size=len(p));v/=np.linalg.norm(v)
 ll,g=F.func(p);h=1e-5;err=abs(g@v-(F.func(p+h*v)[0]-F.func(p-h*v)[0])/(2*h))
 assert err<1e-4 and abs(2*ll-t.D)<1e-6 and abs(t.check)<.001
 print(t.u,t.m,t.f,err,t.check)
for t in df.query('k==211 and f==0 and m<3 and u!=3').itertuples():
 d=df.query('u==@t.u and m==@t.m and f==1').D.iloc[0]-t.D
 assert chi2.sf(d,1)<.001
print('Verified')
