from model import Fit, get, models, np
import csv
rows=[]
for r in csv.DictReader(open('fit.csv')):
 u,m,f,k=map(int,[r[x] for x in ('u','m','f','k')])
 if u>2 or m>2 or f or k!=141:continue
 F=Fit(u,m,k);p=np.load(get(u,m,k))['p']
 D=2*F.func(p)[0]
 assert F.N==917 and abs(D-float(r['D']))<1e-6 and F.q==int(r['q']) and abs(p[-1]-float(r['rho']))<1e-8
 a,b=[np.concatenate([p[z] for z in F.slices[d::3]]) for d in (1,2)]
 x=np.r_[a,b]
 row=dict(unit=u,model=models[m],D=D,q=F.q,b_s=sum(a<=1e-6),b_second=sum(b<=1e-6),exact_zero=sum(x==0),min_positive=min(x[x>0]))
 for key,q in [('nominal',F.q),('scenario',F.q-sum(x<=1e-6))]:
  row[key+'_q']=q
  for name,c in zip(['AIC','BIC','CAIC'],[2,np.log(F.N),np.log(F.N)+1]):row[key+'_'+name]=D+c*q
 rows.append(row)
 print(*(round(float(v),4) if isinstance(v,float) else v for v in row.values()))
assert len(rows)==6
with open('boundary_ic_check.csv','w') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
