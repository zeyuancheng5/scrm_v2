from update_s1_results import FIGURES, MATERIALS, PROJECT, plot_item_rmse
import numpy as np,pandas as pd
from pathlib import Path
import shutil,sys
table=FIGURES.parent/'tables'/'position_bias.csv'
def compute():
    a=pd.read_csv(PROJECT/'results/ana/sim1/source_data/S1/recovery_by_rep.csv').query('fit_valid==1')
    rows=[]
    for (nm,I,J),sub in a.groupby(['nm','N','P']):
     n,m=map(int,nm.split('-'));k=n+m*(n-m)
     E=[]
     for r in sub.rep:
      d=Path(PROJECT/'results/raw/S1/raw')/nm/f'N{I}_P{J}'/f'rep{r:04}'
      def load(q):return np.stack([np.load(d/f'param_{q}_{i}.npy') for i in range(I)])
      E.append((load('hat')-load('true')).mean(0))
     row=dict(nm=nm,I=I,J=J)
     for q,x in zip(['tau','lam','zet'],np.split(np.mean(E,0),[k,k+n])):
      row[q]=abs(x).mean();row[q+'med']=np.median(abs(x));row[q+'first']=x[0];row[q+'last']=x[-1]
     rows.append(row)
    assert len(a)==7174
    pd.DataFrame(rows).to_csv(table,index=False)
if '--recompute' in sys.argv: compute()
b=pd.read_csv(table).set_index(['nm','I','J'])
assert b.index.is_unique and len(b)==72
np.testing.assert_allclose(b[['tau','lam','zet']].mean(),[.01307,.01897,.03337],atol=.00001)
data = b.reset_index().rename(columns={"I":"N","J":"P","lam":"lambda","zet":"zeta"})
plot_item_rmse(data, ylabel="Mean absolute bias", stem="position_bias")
shutil.copyfile(FIGURES/"position_bias.pdf", MATERIALS/"sim1_position_bias.pdf")
