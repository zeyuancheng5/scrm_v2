from fit import *
exec(open('summary.py').read().split('rows=[]')[0])
sys.path.insert(0,str(Path('../../../results/ana/E/appendix_d').resolve()))
import build_cross_model_correlations as cross
old=pd.read_csv('../../../results/ana/E/workbook_data/person_scores.csv')
df=pd.read_csv('fit.csv')
def partial(y,x,z):
 def res(y):return y-np.polyval(np.polyfit(z,y,1),z)
 return cor(res(y),res(x))
tables=dict(count_fit=[],partial_two=[],partial_uni=[],cross_model=[])
for u in [1,2]:
 a=old[old.unit==f'Unit{u}'].reset_index(drop=True)
 s,r=[x.mean(1) for x in obs(params(u)[0])]
 assert len(s)==917 and np.allclose(a.mean_s,s) and np.allclose(a.mean_r,r)
 h,w=(s+r)/2,(s-r)/2
 T=np.load(Path('emout')/f'tree{u}.npz')
 E,H,N=[np.load(f'fits/eap{u}_{m}.npy') for m in [0,1,3]]
 N=N.reshape(917,-1)[:,0];N*=np.sign(cor(N,r))
 def base(m):
  row=df.query('u==@u and m==@m and k==141 and f==0').iloc[0];return row.q,row.D
 fits=[base(0)];scores=[E]
 for m in range(3):
  files=[Path('emout')/f'{u}{m}{idx}.npz' for idx in (0,1,2)]
  file=min([f for f in files if "coarse" not in f.name and f.exists() and np.load(f)['success']],key=lambda f:np.load(f)['D']);z=np.load(file);p=z['p']
  F=Ext(u,m,141);D,Y,co,W=F.obj(p,True)
  ll=0
  for j in range(0,917,40):
   eta=co[j:j+40]@F.B+W;den=logsumexp(eta,axis=1);ll+=den.sum()
   assert np.max(abs(np.exp(eta-den[:,None])@F.B[1:3].T-Y[j:j+40]))<1e-7
  assert abs(D+2*ll)<1e-7
  print(file,z['success'],D,Ext(u,m,301).obj(p,True)[0],p[F.n:].min(),p[F.n:].max(),[cor(x,y) for x,y in zip(E.T,Y.T)],flush=True)
  scores.append(Y);fits.append((F.q,D))
 fits.extend([base(1),base(3),(float(T['q']),float(T['D']))])
 for q,d in fits:tables['count_fit'].append([q,d,d+2*q,d+np.log(917)*q,d+(np.log(917)+1)*q])
 tree=T['E'];print('native',partial(tree[:,0],h,w),partial(tree[:,1],w,h))
 for X in scores+[H,tree,N[:,None]]:
  for y in X.T:
   b,c=partial(y,s,r),partial(y,r,s)
   tables['partial_uni' if X.shape[1]==1 else 'partial_two'].append([b,b*b,c,c*c])
 V=[x[2] for x in cross.collect_scores(f'Unit{u}',a)]
 print('misc',*[cor(N,V[j]) for j in [8,10,11]],cor(V[8],V[9]))
 C=np.array([[cor(y,x) for x in E.T] for y in [*H.T,*tree.T,N,V[3],V[4],V[7],V[8],V[10],V[11]]])
 tables['cross_model']=C if u==1 else np.c_[tables['cross_model'],C]
for k,v in tables.items():
 print(k,np.round(v,0 if k=='count_fit' else 2));np.savetxt(root/(k+'.csv'),v,delimiter=',')
