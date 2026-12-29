from pathlib import Path
import numpy as np,pandas as pd
d=Path('grid_s4')
f=pd.read_csv(d/'nine.csv')
assert len(f)==54
for i,row in f.iterrows():
 def read(k):return np.load(d/f'eap_{int(row.u)}_{int(row.m)}_{int(k)}.npy')
 f.loc[i,'eap281']=abs(read(row.k)-read(281)).max()
f.to_csv(d/'nine_verified.csv',index=False)
p=f.set_index(['u','m','k'])
a=r'''\begin{table}[H]
\centering
\begin{threeparttable}
\caption{SCRM estimates and fit across integration rules}
\label{table:emp_grid}
\small
\renewcommand{\arraystretch}{.82}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
Grid & $-2\mathrm{LL}$ & $\hat\rho$ & $s$ span & $r$ span & MAE & SRMSR & $D_{\mathrm{EAP}}$ & $\Delta$AIC \\
'''
for u in (1,2):
 a+=r'\midrule'+f'\n\\multicolumn{{9}}{{c}}{{Unit {u}}} '+r'\\'+'\n'
 for k in (-71,-101,-141,-211,71,101,141,211,281):
  v=p.loc[u,0,k];h=p.loc[u,1,k]
  name=('GH' if k<0 else 'EQ')+str(abs(k))
  e=f'{v.eap281:.3f}'.lstrip('0') if k!=281 else '--'
  if e=='.000':e='$<.001$'
  a+=f'{name} & {v.D:.2f} & {v.rho:.3f} & {v.s:.2f} & {v.r:.2f} & {v.mae:.2f} & {v.sr:.4f} & {e} & {v.A-h.A:.2f}'.replace(' & 0.0',' & .0',1).replace(' & 0.3',' & .3',1).replace(' & 0.2',' & .2',1)+r' \\'+'\n'
a+=r'''\bottomrule
\end{tabular*}
\begin{tablenotes}[flushleft]\footnotesize
\item \textit{Note.} GH and EQ denote Gauss--Hermite and equally spaced nodes per dimension. Spans are mean within-item slope ranges. MAE is multiplied by $10^3$. SRMSR denotes $\operatorname{SRMSR}_{\mathrm{joint}}$. $D_{\mathrm{EAP}}$ is the largest absolute difference from EQ281 across examinees and both dimensions. $\Delta$AIC is AIC for the SCRM minus AIC for SCRM-h.
\end{tablenotes}
\end{threeparttable}
\end{table}
'''
(d/'nine_table.tex').write_text(a)
for k in (-71,-101,-141,-211,71,101,141,211):
 x=f[f.k==k].set_index(['u','m']);y=f[f.k==281].set_index(['u','m'])
 print(k,(x-y if False else x.select_dtypes('number').sub(y.select_dtypes('number')).abs().max()).round(7).to_dict())
