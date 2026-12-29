"""Offline analysis of the released statistics. No model fitting or private inputs."""
import sys,os,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import chi2,ttest_ind_from_stats
from Appendix_C.reliability import table
from Empirical.curves import evaluate
root=Path(__file__).resolve().parent
out=root/'rebuilt'
out.mkdir(exist_ok=True)
def read(p):return pd.read_csv(root/p,low_memory=False)
def save(x,f):x.to_csv(out/(f+'.csv'),index=False)
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-7)
x=read('Sim1/results/position_bias.csv').groupby(['I','J'])[['lamfirst','lamlast','zetfirst','zetlast']].mean()
check(x.iloc[-1].round(3),[.052,-.054,.112,-.112]);save(x.reset_index(),'Sim1_endpoints')
for section,name in [('Sim1','recovery'),('Supp1','recovery_by_layer')]:
    v=read(f'{section}/results/metrics/{name}.csv')
    g=['nm','N','P']+(['layer'] if section=='Supp1' else [])
    save(v.groupby(g).converged.agg(['count','sum','mean']).reset_index(),section+'_convergence')
    save(v[v.converged==1].groupby(g)[['A_rmse','R_rmse','b_rmse','r_g','r_t']].mean().reset_index(),section+'_recovery')
s=read('Sim2/results/final/scores.csv')
z=s[s.active].groupby(['model','nm','s','r'])[['pp','pt','tt','tp']].mean().groupby('model').mean()
check(z,read('Sim2/results/final/rotation_summary.csv').set_index('model').loc[z.index])
save(z.reset_index(),'Sim2_rotations')
v=read('Sim2/results/sim2_all_fits.csv')
w=v.query('converged==1 and kappa_s>=.5 and kappa_r>=.5 and model in ["SCRM","SCRM-h","SCRM-Linear"]')
save(w.groupby(['model','nm','kappa_s','kappa_r'])[[c for c in v if c.startswith('abs_') and 'true' in c]].mean().groupby('model').mean().reset_index(),'Sim2_channels')
os.chdir(root/'Sim3/Sim3_EQ141_fast')
sys.path.insert(0,os.getcwd())
from tables import summary
summary(out,read('Sim3/results/fits.csv').to_dict('records'),True)
os.chdir(root)
for name in ['selection','absolute_fit']:
    pd.testing.assert_frame_equal(read(f'Sim3/results/{name}.csv'),read(f'rebuilt/tables/{name}.csv'),check_dtype=False,atol=1e-9)
g=read('Appendix_B/results/ten_verified.csv')
assert len(g)==60
g['diff_from_141']=g.D-g.groupby(['u','m']).D.transform(lambda a:a[g.k.loc[a.index]==141].iloc[0])
save(g,'Appendix_B_grid')
c=table();check(c.round(3),[[.703,.596],[.676,.589],[.628,.651],[.628,.638]])
save(c.reset_index(),'Appendix_C_reliability')
t=read('Empirical/results/fit.csv').query('u<3')
check(t.D+t.q*np.log(917),t.B)
v=t.query('m<3').pivot(index=['u','m'],columns='f',values='D')
v['G2']=v[1]-v[0];v['approx_p']=chi2.sf(v.G2,1)
save(v.reset_index(),'Empirical_LRT')
a=read('Empirical/results/selection.csv').query('unit==2')
print('Unit 2 Welch',ttest_ind_from_stats(*a[['mean','sd','n']].values.ravel(),equal_var=False))
rows=[]
for u in [1,2]:
    c=read(f'Empirical/results/channel_cov_{u}.csv').values
    n=len(c)//2
    r=c/np.sqrt(np.outer(c.diagonal(),c.diagonal()))
    ix=~np.eye(n,dtype=bool)
    rows.append([u,r[:n,:n][ix].mean(),r[n:,n:][ix].mean(),r[:n,n:][ix].mean(),c[:n,n:].sum()/np.sqrt(c[:n,:n].sum()*c[n:,n:].sum())])
check(np.round(rows,3),[[1,.295,.114,.125,.493],[2,.240,.192,.101,.345]])
save(pd.DataFrame(rows,columns='unit ss rr sr mean_sr'.split()),'Empirical_correlations')
d=evaluate(out)
b=d.query('sample=="917"').groupby(['unit','dimension']).increment.apply(lambda s:(s<=1e-6).sum())
print('Zero increments',b.to_list())
save(b.reset_index(),'Empirical_zeros')
z=read('Supp2/results/boundaries.csv');assert len(z)==398 and z.reject05.sum()==15
save(z.groupby(z.M0_s+z.M0_r>0).reject05.agg(['size','mean','sum']).reset_index(),'Supp2_typeI')
l=read('Supp2/results/metrics/nested_lrt_by_rep.csv').query('nested_lrt_valid==1')
save(l.groupby(['rho_true','nm'])[['correct_select_lrt','correct_select_bic']].sum().reset_index(),'Supp2_selection')
f=read('Supp3/results/option_channel_comparison.csv')
save(f.groupby(['unit','model'])[['s','r','ds','dr']].mean().reset_index(),'Supp3_option_slopes')
v=read('Supp4/results/fits.csv')
v['improvement']=v.groupby('unit').D.transform('first')-v.D;save(v,'Supp4_relaxation')
f=read('Supp5/results/variance.csv')
check(f.response+f.other+f.within_quintile_means,f.total)
f['observed_minus_implied']=f.observed-f.total;save(f,'Supp5_variance')
import plots
plots.make(root,out)
print('All 11 sections processed. Outputs in',out)
