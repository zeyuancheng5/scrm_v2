from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'Empirical_rerun/em141'))
from model import *
import csv
out={}
for v in csv.DictReader(open('fit.csv')):
 u,m=int(v['u']),int(v['m'])
 if u>2 or int(v['f']):continue
 F=Fit(u,m,211 if m==3 else 141)
 j=load(u)[0]
 assert len(F.X)==917
 p=np.load(get(u,m,F.k))['p']
 assert abs(2*F.func(p)[0]-float(v["D"]))<1e-5;print(u,m,-2*F.func(p)[0],v['D'],F.q,v['q'])
 b=F.beta(p)
 out[f'{u}_{m}']=dict(m=j['m_design'],n=j['n_design'],states=j['state_design'],beta=[x.tolist() for x in b],rho=float(v['rho']),q=F.q,D=float(v['D']))
 assert F.q==int(v['q'])
assert len(out)==10
(root/'Sim3_EQ141/truth.json').write_text(json.dumps(out))
