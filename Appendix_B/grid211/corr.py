exec(open('summary.py').read().split('rows=[]')[0])
df=pd.read_csv('fit.csv')
def fmt(v,n=3):return f'{v:.{n}f}'.replace('-0.','-.').removeprefix('0') if abs(v)<1 else f'{v:.{n}f}'
def row(*args):return ' & '.join(map(str,args))+r' \\'+'\n'
corr={}
for u in [1,2]:
 F,p=params(u);s,r=[Y.mean(1) for Y in obs(F)]
 old=pd.read_csv('../../../results/ana/E/workbook_data/person_scores.csv');old=old[old.unit==f'Unit{u}']
 def resid(a,b):return a-np.polyval(np.polyfit(b,a,1),b)
 def add(n,y):
  corr.setdefault(n,[]).extend(['$'+fmt(v)+'$' for v in [cor(y,s),cor(y,r),cor(resid(y,r),resid(s,r)),cor(resid(y,s),resid(r,s))]])
 for m in [0,1,2,3,4]:
  G,p=params(u,m);E=G.func(p,True)[1]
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
ct=''.join(row(n,*v) for n,v in corr.items());print(ct)
