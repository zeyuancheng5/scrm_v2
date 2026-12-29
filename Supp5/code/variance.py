import sys
sys.path.insert(0,'.')
exec(open('summary.py').read().split('rows=[]')[0])
def evaluate(k):
 rows=[]
 for u in (1,2):
  F,p=params(u);b=F.beta(p);e=F.func(p,True)[1]
  assert len(e)==917 and np.allclose(e,np.load(f'fits/eap{u}_0.npy'))
  for d,(Y,V) in enumerate(zip(obs(F),channels(F))):
   t=np.linspace(-7,7,k);a=np.broadcast_to(e[:,d,None],(917,k));c=np.broadcast_to(t,a.shape)
   w=softmax(-.5*(c-p[-1]*a)**2/(1-p[-1]**2),axis=1)
   H=np.stack([np.ones_like(a),*([a,c] if not d else [c,a])]).reshape(3,-1);mu=var=0
   for v,B in zip(V,b):
    pr=softmax(B.T@H,axis=0);mu+=v@pr/len(b);var+=(v**2@pr-(v@pr)**2)/len(b)**2
   mu=mu.reshape(a.shape);var=var.reshape(a.shape);avg=(mu*w).sum(1)
   for q,g in enumerate(np.array_split(e[:,d].argsort(),5),1):
    y=Y[g].mean(1);z=np.array([(var[g]*w[g]).sum(1).mean(),(((mu[g]-avg[g,None])**2)*w[g]).sum(1).mean(),np.var(avg[g])])
    assert abs(z.sum()-((var[g]+mu[g]**2)*w[g]).sum(1).mean()+avg[g].mean()**2)<1e-10
    rows.append([u,d,q,len(g),y.var(),*z,z.sum()])
    if q==1 and not d:
     sel=y==1;print(k,u,sel.sum(),np.var(np.where(sel,1,y[~sel].mean()))/y.var(),y[~sel].var(),e[g,d].min(),e[g,d].max())
 return np.array(rows)
a=evaluate(141);b=evaluate(301)
print('301',abs(a-b).max())
print(a[::5].round(6));print(a[:,8].reshape(4,5).round(3))
pd.DataFrame(a,columns='unit channel0s1r quintile n observed response other within_quintile_means total'.split()).to_csv('supp5/variance.csv',index=False)
