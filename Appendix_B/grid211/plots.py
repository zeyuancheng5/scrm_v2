exec(open('summary.py').read().split('rows=[]')[0])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,textwrap,shutil
from matplotlib.colors import BoundaryNorm
from scipy.stats import gaussian_kde
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10,'axes.titlesize':10,'axes.linewidth':.8,'pdf.fonttype':42,'legend.frameon':False,'axes.axisbelow':True,'xtick.labelsize':9,'ytick.labelsize':9,'xtick.major.size':3,'ytick.major.size':3,'lines.linewidth':1.55})
def style(ax):
 ax.grid(axis='y',color='#D1D5DB',lw=.55,alpha=.75)
 ax.tick_params(width=.8,length=3,labelsize=9)
 for side in ax.spines.values():side.set_linewidth(.8)
MATERIALS=PREVIEWS=Path('figs');MATERIALS.mkdir(exist_ok=True)
def panels(n,w=10,h=5):return plt.subplots(2,n,figsize=(w,h),layout='constrained')
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig('figs/'+name+'.'+ext,dpi=130,bbox_inches='tight')
fig,A=panels(3);sc,C=panels(4);lat=plt.figure(figsize=(10.6,5.9),layout='constrained');outer=lat.add_gridspec(2,3);sens,T=panels(3,10,5)
colors=['#005B96','#B30000'];x=np.linspace(-4,4,801);sur=[];prev=[]
for u in [1,2,3]:
 F,p=params(u);b=F.beta(p);e=Fit(1 if u==3 else u,0,211).func(p,True)[1];M=np.array(load(u)[0]['m_design'])
 if u==3:p[F.slices[21].start]=-40;e=Fit(1,0,211).func(p,True)[1]
 if u!=2:prev.append((F,p,e))
 if u==3:break
 i=u-1
 for d in range(3):
  ax=A[i,d];ax.set_xlabel([r'$s$',r'$r$','State index'][d]);ax.set_ylabel([r'$\lambda_s$',r'$\zeta_r$',r'$\tau_u$'][d])
  for j,m in enumerate([2,3]):
   Y=[];Z=[]
   for t in np.where(M==m)[0]:
    if d==2:y=b[t][0];z=np.arange(1,len(y)+1)
    else:
     y=np.r_[0,inc(F,p,d+1)[t]].cumsum();y-=y.mean();z=np.unique(channels(F)[d][t])
     H=np.stack([x*0+1,x if not d else x*0,x if d else x*0]);Z.append(channels(F)[d][t]@softmax(b[t].T@H,axis=0))
    Y.append(y)
   ax.plot(z,np.array(Y).T,c=colors[j],alpha=.45,lw=1.18);ax.plot(z,np.mean(Y,0),['o-','s--'][j],ms=4,lw=1.55,c=colors[j],label=f'$m={m}$');ax.set_xticks(np.arange(1,9) if d==2 else np.arange(-2,4) if d else z)
   if d<2:
    q=C[j,2*i+d];q.plot(x,np.array(Z).T,color=colors[j],alpha=.65,lw=1.18);q.plot(x,np.mean(Z,0),c='k',lw=1.6);q.set_ylim((-2,3.1) if d else (.95,4.05));q.set_xlabel([r'$\phi$',r'$\theta$'][d]);q.set_title('Unit '+str(u)+'   '+[r'$S_s(\phi)$',r'$S_r(\theta)$'][d])
    if i+d==0:q.set_ylabel(f'$m={m}$',fontsize=11)
  if i+d==0:ax.legend(fontsize=8)
  a,c=(e.T if d==2 else (e[:,d],obs(F)[d].mean(1)))
  xl=(-3.4,3.6) if d!=1 else (-3.2,2.8)
  if d<2:
   gs=outer[i,d].subgridspec(2,1,height_ratios=[.27,1],hspace=.02)
   q=lat.add_subplot(gs[0]);ax=lat.add_subplot(gs[1],sharex=q)
   v=gaussian_kde(a,bw_method=.25 if not i and not d else 'scott')(x)
   q.fill_between(x,0,v,color='.80',lw=0);q.plot(x,v,color='black',lw=1)
   q.set_ylim(0,v.max()*1.1);q.set_yticks([]);q.tick_params(bottom=False,labelbottom=False)
   q.spines[['left','right','top']].set_visible(False)
   if not i:q.set_title([r'$s$-channel projection',r'$r$-channel projection'][d])
   ax.set_ylim([(.85,4.15),(-.35,2.8)][d]);ax.set_yticks([[1,2,3,4],[0,1,2]][d])
   if not d:ax.axhline(M.mean(),color='.4',lw=.9,ls='--',zorder=3)
   ax.scatter(a,c,s=10,facecolors='none',edgecolors='black',linewidths=.4,alpha=.50)
   ax.set_ylabel([r'Mean selections $\bar s$',r'Mean correctness $\bar r$'][d])
   if not d:ax.annotate(f'Test Unit {u}',xy=(-.23,.6),xycoords='axes fraction',rotation=90,ha='center',va='center')
  else:
   ax=lat.add_subplot(outer[i,d]);ax.set_ylim(-3.2,2.8)
   if not i:ax.set_title('Joint EAP density')
   g,h=np.mgrid[-3.4:3.6:190j,-3.2:2.8:190j]
   v=gaussian_kde([a,c],bw_method=.32 if not i else 'scott')(np.stack([g.ravel(),h.ravel()])).reshape(g.shape)
   levels=np.array([.015,.04,.09,.18,.32,.50,.70,.88])*v.max()
   ax.scatter(a,c,s=6,c='.43',alpha=.32,linewidths=0)
   ax.contourf(g,h,v,levels=np.r_[levels,v.max()*1.01],cmap='Greys',alpha=.55)
   ax.contour(g,h,v,levels=levels,colors='.18',linewidths=.62)
   ax.set_ylabel(r'$\hat\theta$')
  style(ax);ax.set_xlim(xl);ax.set_xlabel([r'$\hat\phi$',r'$\hat\theta$',r'$\hat\phi$'][d])
  ax.scatter(a[excluded],c[excluded],marker='^',s=16,c=colors[1],alpha=.85,linewidths=.15,edgecolors='white',zorder=5)
  assert min(a)>=xl[0] and max(a)<=xl[1] and min(c)>=ax.get_ylim()[0] and max(c)<=ax.get_ylim()[1],(i,d,min(a),max(a),min(c),max(c))
 a,c=map(np.ravel,np.meshgrid(x[::4],x[::4]));l,r,k,det=info(b,a,c);print(u,l[a==0][100],r[c==0][100],k.max(),det.max())
 sur.append(pd.DataFrame(dict(unit='Unit'+str(u),phi=a,theta=c,I_phi_joint=l,I_theta_joint=r,SE_phi=l**-.5,SE_theta=r**-.5,kappa_I=k,det_I=det)))
for d in range(2):
 ax,q,z=T[d];a,c=[inc(F,p,d+1).sum(1) for F,p,e in prev];a,c=[np.delete(v,7) if d else v for v in (a,c)];ax.scatter(a,c,color=colors[0]);lim=max(*a,*c)*1.06;ax.plot([0,lim],[0,lim],'--',color='.45',lw=.9);ax.set_xlabel('Span (917)');ax.set_ylabel(['$s$','$r$'][d]+' span (893)')
 a,c=[e[:,d] for F,p,e in prev];q.axhline(0,color='.4',ls='--',lw=.85)
 for mask,col,mark in zip([~excluded,excluded],colors,['o','^']):q.scatter(a[mask],(c-a)[mask],s=9,color=col,marker=mark,alpha=.55,linewidths=0)
 lab=[r'$\hat\phi$',r'$\hat\theta$'][d];q.set_xlabel(lab+' (917)');q.set_ylabel('Change in '+lab)
 for j,(F,p,e) in enumerate(prev):z.plot(x,info(F.beta(p),x if not d else x*0,x if d else x*0)[d],['-','--'][j],color=colors[j],label=str(F.N))
 z.set_xlabel([r'$\phi$',r'$\theta$'][d]);z.set_ylabel([r'$I_{\phi,\mathrm{joint}}$',r'$I_{\theta,\mathrm{joint}}$'][d]);z.legend()
 if not d:
  z.set_yscale('log')
  for a,t in zip(T[0],['A   Item slopes','B   EAP changes','C   Joint information']):a.set_title(t)
for ax in [*A.flat,*C.flat,*T.flat]:style(ax)
for column in A.T:
 limits=np.array([ax.get_ylim() for ax in column])
 for ax in column:ax.set_ylim(limits[:,0].min(),limits[:,1].max())
for i,ax in enumerate(A[:,0]):
 ax.annotate(f'Unit {i+1}',xy=(-.235,.5),xycoords='axes fraction',rotation=90,va='center',ha='center',fontsize=12)
if '--items-only' in sys.argv:
 for f,n in [(fig,'slopes'),(sc,'scf')]:
  save(f,n);shutil.copy('figs/'+n+'.pdf','../../../manuscript/materials/refined_'+n+'.pdf')
 sys.exit()
if '--slopes-only' in sys.argv:
 save(fig,'slopes')
 shutil.copy('figs/slopes.pdf','../../../manuscript/materials/refined_slopes.pdf')
 sys.exit()
for f,n in zip([fig,sc,lat,sens],['slopes','scf','latent','sensitivity']):save(f,n)
surface=pd.concat(sur);source=Path('../../../results/ana/E/prepare_empirical_figures.py').read_text().splitlines()
exec(textwrap.dedent('\n'.join(source[147:324])).replace('empirical_scrm_information',"information").replace("lw=1.8","lw=1.55").replace("spine.set_linewidth(0.9)","spine.set_linewidth(0.8)").replace("figure.savefig(MATERIALS","for ax in axes[:,:2].flat:style(ax)\nfigure.savefig(MATERIALS"))
for f in MATERIALS.glob('*.pdf'):shutil.copy(f,'../../../manuscript/materials/refined_'+f.name)
from PIL import Image
out=Image.new('RGB',(960,900),'white')
for i,f in enumerate(sorted(MATERIALS.glob('*.png'))):
 im=Image.open(f);im.thumbnail((480,300));out.paste(im,(480*(i%2),300*(i//2)))
out.save('preview.png')
