exec(open('summary.py').read().split('rows=[]')[0])
t=Path('../../../manuscript/261219_SCRM.tex')
s=t.read_text()
d=pd.read_csv('fit.csv');q=pd.read_csv('adjusted_q3.csv');prev=pd.read_csv('../final/fit.csv')
def fmt(x,n=3):return f'{x:.{n}f}'.replace('-0.','-.').removeprefix('0') if abs(x)<1 else f'{x:.{n}f}'
def row(*v):return ' & '.join(map(str,v))+r' \\'
def subrows(label,body):
 global s
 i=s.index('\\midrule\n',s.index('\\label{table:'+label+'}'))+9
 j=s.index('\\bottomrule',i)
 if s[i:j].strip()!=body.strip():print('changed',label)
 s=s[:i]+body.strip()+'\n'+s[j:]
fit=[];grid=[];sens=[]
for u in [1,2,3]:
 x=d.query('u==@u and k==211');y=prev.query('u==@u and k==212')
 print('delta212',u,abs(x.D.values-y.D.values).max())
 for v in x.query('f==0').itertuples():
  m=v.m;name=models[m].split('_')[0];F,p=params(u,m);e=F.func(p,True)[1]
  np.save(f'fits/eap{u}_{m}',e)
  if u<3:
   lr=ci='--'
   if m<3:
    l,h=np.quantile(np.load(f'bootstrap/rho{u}{m}.npy'),[.025,.975])
    ci='$'+fmt(v.rho)+r'\;['+fmt(l)+', '+fmt(h)+']$'
    lr=fmt(x.query('m==@m and f==1').D.iloc[0]-v.D,2)
   a=q.query('unit==@u and model==@name')
   fit.append(row(u if not m else '',name,ci,v.q,round(v.D),round(v.A),round(v.B),round(v.B+v.q),f'{v.mae:.2f}',fmt(v.sr,4),*[fmt(a[a.channel==c].adjusted.abs().max()) for c in 'sr'],lr))
  if not m:
   G,r=params(u,0,251);assert np.load(get(u,0,251))['success']
   print('delta251',u,abs(v.D-2*G.func(r)[0]),abs(e-G.func(r,True)[1]).max())
   if u!=2:sens.append(row(F.N,fmt(v.rho),f'{v.mae:.2f}',fmt(v.sr,4),fmt(v.first,2),fmt(v.L,2),fmt(np.delete(inc(F,p,2).sum(1),7).mean(),2),fmt(v.peak,1),fmt(v.det,1)))
 if u<3:fit.append(r'\addlinespace')
 for k in [-31,-61,-81,-101,141,65,211,212,251]:
  z=prev if k in (65,212) else d;key=211 if k==65 else k
  v=z.query('u==@u and m==0 and f==0 and k==@key').iloc[0]
  rule=f'GH{-k}' if k<0 else '$'+str(211 if k==65 else k)+r'\times '+str(51 if k==141 else k)+'$'
  grid.append(row(['1 (917)','2 (917)','1 (893)'][u-1] if k==-31 else '',rule,f'{v.D:.2f}',fmt(v.rho),fmt(v.L,2),fmt(v.Z,2),f'{v.mae:.2f}',fmt(v.sr,4)))
 grid.append(r'\addlinespace')
subrows('msc_emp','\n'.join(fit));subrows('pr_emp',Path('correlations.txt').read_text());subrows('u1_sensitivity','\n'.join(sens));subrows('grid','\n'.join(grid))
s=s.replace(r'''To determine the numerical precision required for these comparisons, the SCRM was first fitted at several quadrature resolutions in both units and in the reduced Unit 1 sample described below (Appendix \ref{app:grid}).
A common grid of 212 equally spaced nodes per dimension was then used for estimation and scoring.''',r'''In Unit 1, single-option responses were concentrated among a small group of examinees, and the estimated slopes for selection breadth were sensitive to the quadrature rule. The SCRM was therefore refitted on successively finer grids in both units and in the reduced Unit 1 sample (Appendix \ref{app:grid}). Increasing the number of equally spaced nodes per dimension from 211 to 251 left the log-likelihood, latent correlation, and mean slope spans unchanged at the reported precision. For comparability, all five models were estimated and scored with 211 nodes per dimension on $[-7,7]$, including zero.''')
s=s.replace('The last two grids agreed to two decimals on $-2$LL and both spans. Increasing the final 212 nodes per dimension to 301 at fixed estimates changed',r'The $211\times211$ grid was used for the analyses. Reevaluation at 301 nodes per dimension with parameters held fixed changed')
assert '212 equally spaced' not in s and 'final 212 nodes' not in s and t.read_text()==Path('before.txt').read_text()
t.write_text(s)
print('quintile check',abs(np.load('quints.npy')-np.load('../final/quints.npy')).max())
