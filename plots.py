"""Regenerate analytical panels from non-person-level inputs."""
def make(root,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np,pandas as pd,importlib.util
    def read(p):return pd.read_csv(root/p)
    def close(name):
        plt.tight_layout()
        plt.savefig(out/(name+'.pdf'),bbox_inches='tight')
        plt.close()
    spec=importlib.util.spec_from_file_location('lines',root/'Sim2/merged_4x4/analysis/plot_dim_lines.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.FIGURES=out
    mod.plot(read('Sim2/results/final/dim_lines_updated.csv'))
    t=read('Sim1/results/baseline_rmse_with_latent.csv')
    for columns,name in [(['tau','lambda','zeta'],'item'),(['phi','theta'],'latent')]:
        fig,axes=plt.subplots(len(columns),3,figsize=(10,2.5*len(columns)))
        for row,y in zip(axes,columns):
            for ax,(n,g) in zip(row,t.groupby('N')):
                for k,v in g.groupby('nm'):ax.plot(v.P,v[y],'.-',label=k)
                ax.set(title=f'I = {n}',ylabel=y+' RMSE',xlabel='J')
        axes[0,-1].legend(fontsize=6,ncol=2)
        close('Sim1_'+name)
    t=read('rebuilt/tables/selection.csv')
    for case,x in t.groupby('case'):
        fig,axes=plt.subplots(2,1,figsize=(10,6))
        for ax,(u,g) in zip(axes,x.query('criterion!="D"').groupby('unit')):
            g.pivot(index=['gen','criterion'],columns='model',values='pct').plot.bar(stacked=True,ax=ax,rot=20,fontsize=7)
            ax.set(ylabel=f'Unit {u} (%)',ylim=(0,100));ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=7)
        close('Sim3_'+case)
    for sample in ['917','893','relaxed']:
        fig,axs=plt.subplots(2,4,figsize=(12,5))
        slopes=read('rebuilt/slopes.csv')
        for u,row in enumerate(axs,1):
            for d in [0,1]:
                for j,g in slopes[(slopes.unit==u)&(slopes['sample']==sample)&(slopes.dimension==d)].groupby('item'):
                    row[d].plot(g.level,g.slope,'.-',lw=.8)
                    v=read(f'rebuilt/curve_{u}_{sample}_{j}_{d}.csv')
                    row[2+d].plot(v.x,v.expected,lw=.8)
            for ax,title in zip(row,['Selection slope','Correctness slope','Expected s','Expected r']):ax.set_title(f'Unit {u} · {title}',size=9)
        close('channels_'+sample)
    fig,axs=plt.subplots(2,4,figsize=(12,5))
    for u,row in enumerate(axs,1):
        for d in [0,1]:
            v=read(f'rebuilt/info_{u}_917_{d}.csv')
            for ax,c in zip(row,['Iphi','Itheta','kappa','det']):
                ax.plot(v.x,v[c],label=['theta = 0','phi = 0'][d]);ax.set_title(f'Unit {u} · {c}')
                if c!='kappa':ax.set_yscale('log')
        row[-1].legend(fontsize=7)
    close('information_slices')
    t=read('Empirical/results/density.csv')
    names=['phi1','theta1','phi2','theta2']
    fig,axs=plt.subplots(2,2,figsize=(8,5))
    for ax,((a,b),v) in zip(axs.flat,t.groupby(['x','y'])):
        ax.scatter(v.center_x,v.center_y,s=v['count'],alpha=.7)
        ax.set(xlabel=names[a],ylabel=names[b])
    close('grouped_density_min5')
    t=read('Supp2/results/misspecified_correlation_recovery.csv')
    fig,axes=plt.subplots(2,1,figsize=(9,6))
    for ax,(rho,g) in zip(axes,t.groupby('rho_true')):
        g.pivot(index=['parameter','nm'],columns='fit_setting',values='rmse').plot.bar(ax=ax,fontsize=6,rot=35)
        ax.set_ylabel(f'RMSE (rho={rho})')
    close('Supp2_RMSE')
    t=read('Supp5/results/variance.csv')
    fig,axes=plt.subplots(2,2,figsize=(8,5))
    for ax,((u,d),g) in zip(axes.flat,t.groupby(['unit','channel0s1r'])):
        for c in ['observed','total']:ax.plot(g.quintile,g[c],'.-',label=c)
        ax.set(title=f'Unit {int(u)} · '+['s','r'][int(d)],xlabel='Quintile',ylabel='Variance')
    axes[0,1].legend()
    close('Supp5_variance')
