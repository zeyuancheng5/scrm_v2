from report import *
def path(A,B):
 cut=[-4.,4.]
 for i,j in zip(*np.triu_indices(len(A),1)):
  if B[i]!=B[j]:
   v=(A[j]-A[i])/(B[i]-B[j])
   if -4<v<4:cut.append(v)
 seq=[]
 for l,r in zip(sorted(cut),sorted(cut)[1:]):
  if r-l<1e-10:continue
  k=np.argmax(A+B*((l+r)/2))
  if not seq or seq[-1][1]!=k:seq.append((l,k))
 return seq
rows=[]
for u in [1,2]:
 F,p=params(u)
 for fit in [2,0]:
  a=np.load(o/f'best{u}{fit}.npz')['p']
  for i,(b,(s,h)) in enumerate(zip(F.beta(a),F.states)):
   r=2*h-s;L=np.unique(r);w=s-h
   for phi in [0,-1,1]:
    c=b[0]+phi*b[1]
    A=np.array([logsumexp(c[r==l]) for l in L]);B=np.array([b[2,r==l][0] for l in L])
    R=path(A,B);S=path(c,b[2])
    z=[int(L[k]) for t,k in R]
    neg=inc(F,np.load(o/f'best{u}2.npz')['p'],2)[i]<-1e-6
    for j,l in enumerate(L[1:]):
     cross=[float(t) for (_,k),(t,g) in zip(R,R[1:]) if L[k]<l<L[g]]
     same=[float(t) for (_,k),(t,g) in zip(S,S[1:]) if r[k]<l<r[g] and s[k]==s[g]]
     rows.append([u,i+1,fit,phi,l,neg[j],l in z,bool(cross),bool(same),str(z),str([(round(float(t),3),int(h[k]),int(w[k])) for t,k in S]),str(cross),str(same)])
df=pd.DataFrame(rows,columns='unit item fit phi upper negative modal skipped sameCount rpath states cross same'.split())
df.to_csv(o/'modes.csv',index=False)
print(df.query('fit==2 and phi==0 and negative').to_string(index=False))
print(df.groupby(['fit','phi','negative'])[['modal','skipped','sameCount']].sum())
df['inner']=df.upper<df.groupby(['unit','item','fit','phi']).upper.transform('max')
df['bypass']=df.skipped & ~df.modal
df['both']=df.bypass & df.sameCount
print(df.query('inner').groupby(['fit','phi','negative']).agg({'upper':'size','bypass':'sum','both':'sum'}))
print(df.query('negative and skipped')[['fit','phi','unit','item','upper','rpath','sameCount']])
df.to_csv(o/'modes.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(9,3.25),layout='constrained',sharey=True)
for ax,(u,item) in zip(axes,[(1,7),(2,2)]):
 F,p=params(u);i=item-1;a=np.load(o/f'best{u}2.npz')['p'];r=channels(F)[1][i]
 P=softmax(F.beta(a)[i].T@np.stack([x*0+1,x*0,x]),axis=0)
 for l,c,ls in zip(np.unique(r),['#685A89','#BC5100','#151515','#007698','#00804A'],[':', '--','-','-.',(0,(6,1,1,1))]):
  ax.plot(x,P[r==l].sum(0),lw=1.55,ls=ls,c=c,label=f'$r={l}$')
 ax.set(xlim=(-4,4),ylim=(0,1),xlabel=r'$\theta$',title=f'Unit {u}, Item {item}')
 ax.set_axisbelow(True);ax.grid(axis='y',color='.87',lw=.55)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=5,columnspacing=.8,handletextpad=.35,frameon=False,fontsize=9,handlelength=2.4)
axes[0].set_ylabel('Probability')
for ext in ['png','pdf']:fig.savefig(o/f'modal_levels.{ext}',dpi=100)
shutil.copy(o/'modal_levels.pdf','trialfigs/supp4_modal_levels.pdf')
