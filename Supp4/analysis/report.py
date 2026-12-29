import sys
sys.path.insert(0,'.')
exec(open('summary.py').read().split('rows=[]')[0])
from scipy.stats import spearmanr
o=Path('supp4')
x=np.linspace(-4,4,801)
def sc(F,p,d):
 H=np.stack([x*0+1,x if not d else x*0,x if d else x*0])
 return np.array([ch@softmax(b.T@H,axis=0) for ch,b in zip(channels(F)[d],F.beta(p))])
def main():
 rows=[];steps=[]
 for u in [1,2]:
  F,p=params(u);G=Fit(u,0,301)
  for c,X in zip(['total_selected_s','relative_correct_r'],obs(F)):
   raw=np.loadtxt(f'../../../results/raw/E/data/Unit{u}/response_{c}.csv',delimiter=',',skiprows=1)
   assert np.array_equal(raw,X),(raw.shape,X.shape)
  for m in range(4):
   a=p;spread=0
   if m:
    files=sorted(o.glob(f'{u}{m}?.npz'));fits=[np.load(f) for f in files]
    assert len(fits)==5 and all(z['success'] for z in fits)
    a=max(fits,key=lambda z:z['ll'])['p'];spread=np.ptp([-2*z['ll'] for z in fits])
   ll,E,*_=F.func(a,True);D=-2*ll
   if not m:D0=D;E0=E
   s,r=inc(F,a,1),inc(F,a,2)
   row=[u,m,D,D0-D,a[-1],(s<-1e-6).sum(),(r<-1e-6).sum(),*[cor(v,w) for v,w in zip(E.T,E0.T)],*[spearmanr(v,w).statistic for v,w in zip(E.T,E0.T)],spread,-2*G.func(a,True)[0]-D]
   print(np.round(row,7));rows.append(row)
   np.savez(o/f'best{u}{m}.npz',p=a,E=E)
   if m!=2:continue
   y=sc(F,a,1);dy=y-sc(F,p,1)
   print('SCF decreasing items',np.where(np.min(np.diff(y),axis=1)<-1e-8)[0]+1,'max diff',abs(dy).max(),'central max',abs(dy[:,200:601]).max())
   for i,j in zip(*np.where(inc(F,p,2)<=1e-6)):
    ch=channels(F)[1][i];lo=min(ch)+j;R=obs(F)[1][:,i]
    steps.append([u,i+1,j+1,lo,lo+1,(R==lo).sum(),(R==lo+1).sum(),r[i,j],y[i,200],y[i,600]])
   print('neg',r[r<-1e-6].mean(),'spans',*[np.mean([np.ptp(B[d]) for B in F.beta(a)]) for d in (1,2)])
   if u==2:
    print('example',softmax(F.beta(a)[1].T@np.array([[1,1],[0,0],[-2,2]]),axis=0)[channels(F)[1][1]==2].sum(0))
 for name,dat,cols in [('steps',steps,'unit item step lower upper nlo nhi delta expLow expHigh'),('fits',rows,'unit model D gain rho negS negR phi theta rankPhi rankTheta spread check301')]:
  t=pd.DataFrame(dat,columns=cols.split());t.to_csv(o/(name+'.csv'),index=False)
  if name=='steps':print(t.round(3).to_string(index=False))
if __name__=='__main__':main()
