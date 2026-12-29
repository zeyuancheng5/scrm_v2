from report import *
exec(open('plots.py').read().split('fig,A=panels')[0])
plt.rcParams.update({'font.size':11,'axes.titlesize':11})
red='#B02026';blue='#125780'
def export(f,n):
 name='supp4_selective_'+n
 for ext in ['png','pdf']:f.savefig(o/(name+'.'+ext),dpi=125,bbox_inches='tight')
 shutil.copy(o/(name+'.pdf'),'trialfigs/'+name+'.pdf')
fig,A=panels(3,10,5.4)
for u in [1,2]:
 F,p=params(u);a=np.load(o/f'best{u}2.npz')['p'];M=np.array(load(u)[0]['m_design'])
 B=F.beta(a);N=len(B)
 for d,ax in enumerate(A[u-1]):
  style(ax);ax.set_xlabel(['$s$','$r$','State index'][d]);ax.set_ylabel([r'$\lambda_s$',r'$\zeta_r$',r'$\tau_u$'][d])
  if not d:ax.annotate(f'Unit {u}',xy=(-.235,.5),xycoords='axes fraction',rotation=90,va='center',ha='center',fontsize=12)
  for m in (2,3):
   ys=[]
   for i in np.where(M==m)[0]:
    if d==2:y=B[i][0];z=np.arange(1,len(y)+1)
    else:
     y=np.r_[0,inc(F,a,d+1)[i]].cumsum();y-=y.mean();z=np.unique(channels(F)[d][i])
    ys.append(y);neg=d<2 and min(np.diff(y))<-1e-6
    ax.plot(z,y,color=red if neg else blue,alpha=.86 if neg else .48,lw=1.18)
   ax.plot(z,np.mean(ys,0),'o-' if m==2 else 's--',color='k',lw=1.55,ms=4,label=f'$m={m}$')
  ax.set_xticks([range(1,5),range(-2,4),range(1,9)][d])
  if u==1 and d==0:ax.legend(fontsize=9)
 nr=(N+4)//5
 f,C=plt.subplots(nr,5,figsize=(10,nr*1.86),layout='constrained',squeeze=False)
 for i,q in enumerate(C.flat):
  if i>=N:q.axis('off');continue
  style(q);q.set_title(f'Item {i+1}   $m={M[i]}$');q.set_ylim(-2.2,4.2);q.set_xlim(-4,4);q.set_xticks([-4,-2,0,2,4]);q.set_yticks([-2,0,2,4])
  q.axhline(M[i],color='.45',ls=':',lw=1)
  if i%5:q.set_yticklabels([])
 for d in [0,1]:
  y0,y=sc(F,p,d),sc(F,a,d)
  for i,q in enumerate(list(C.flat)[:N]):
   c=red if min(inc(F,a,d+1)[i])<-1e-6 else blue if d else 'k'
   q.plot(x,y[i],color=c,lw=1.4,ls='--' if d else '-')
   q.plot(x,y0[i],color='.42',lw=1.25,ls='-.' if d else ':')
 f.supxlabel(r'$\phi$ for $S_s$ and $\theta$ for $S_r$',fontsize=11)
 export(f,'scf_unit'+str(u))
for col in A.T:
 lim=np.array([ax.get_ylim() for ax in col])
 for ax in col:ax.set_ylim(lim[:,0].min(),lim[:,1].max())
export(fig,'scrm_parameters')
