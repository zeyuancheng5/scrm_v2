exec(open('summary.py').read().split('rows=[]')[0])
df=pd.read_csv('fit.csv')
def fmt(v,n=3):return f'{v:.{n}f}'.replace('-0.','-.').removeprefix('0') if abs(v)<1 else f'{v:.{n}f}'
def row(*args):return ' & '.join(map(str,args))+r' \\'+'\n'
corr={}
for u in [1,2]:
 F,p=params(u);s,r=[Y.mean(1) for Y in obs(F)]
 old=pd.read_csv('../../../results/ana/E/workbook_data/person_scores.csv');old=old[old.unit==f'Unit{u}']
 assert np.allclose(old.mean_s,s) and np.allclose(old.mean_r,r)
 def resid(a,b):return a-np.polyval(np.polyfit(b,a,1),b)
 def add(n,y):
  y=np.asarray(y)
  assert len(y)==917
  def pc(a,b):return cor(resid(y,b),resid(a,b))
  vals=[cor(y,P),cor(y,T),pc(P,T) if not np.array_equal(y,T) else None,pc(T,P) if not np.array_equal(y,P) else None]
  corr.setdefault(n,[]).extend(['--' if v is None else '$'+fmt(v)+'$' for v in vals])
 for m in [0,1,2,3,4]:
  G,p=params(u,m);E=G.func(p,True)[1]
  if m==0:P,T=E.T
  if m<3:
   for d,y in enumerate(E.T):add(models[m]+[r' $\hat\phi$',r' $\hat\theta$'][d],y)
  elif m==3:add('1D-NRM',E[:,0])
  else:
   for norm in [True,False]:
    L=np.hstack(G.beta(p))[1:].T
    if norm:L=L/np.maximum(np.linalg.norm(L,axis=1,keepdims=True),1e-12)
    R=np.eye(2)
    for _ in range(500):
     H=L@R;U,_,V=np.linalg.svd(L.T@(H**3-H*(H**2).mean(0)));R=U@V
    Y=E@R
    if abs(cor(Y[:,1],s))>abs(cor(Y[:,0],s)):Y=Y[:,::-1]
    for d,y in enumerate(Y.T):add('2D-NRM '+('K' if norm else 'U')+str(d+1),y*np.sign(cor(y,[s,r][d])))
 for n in ['DI-2PL','TF-GPCM']:add(n,old[n+'_theta'])
for n in ['1D-NRM','DI-2PL','TF-GPCM']:corr[n]=corr.pop(n)
for n,v in corr.items():print(row(n,*v),end='')
