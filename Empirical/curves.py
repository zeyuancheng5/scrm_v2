"""Evaluate item and information curves from released coefficients only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
def evaluate(out):
    fits=json.loads((Path(__file__).parent/'results/calibration.json').read_text())
    rows=[]
    for key,fit in fits.items():
        u,sample=key.split('_')
        x=np.linspace(-4,4,401)
        for d in [0,1]:
            a=b=c=np.zeros(len(x))
            axis=np.vstack([x*0+1,x*(d==0),x*(d==1)])
            for j,item in enumerate(fit['items'],1):
                B=np.array(item['beta'])
                s,h=np.array(item['states']).T
                f=[s,2*h-s][d]
                p=softmax(B.T@axis,axis=0)
                l,r=B[1:]
                a=a+l**2@p-(l@p)**2
                c=c+r**2@p-(r@p)**2
                b=b+(l*r)@p-(l@p)*(r@p)
                for z in np.unique(f):
                    rows.append([u,sample,j,d,z,B[d+1,f==z][0]])
                pd.DataFrame(dict(x=x,expected=f@p)).to_csv(out/f'curve_{key}_{j}_{d}.csv',index=False)
            det=a*c-b*b
            pd.DataFrame(dict(x=x,Iphi=det/c,Itheta=det/a,kappa=abs(b)/np.sqrt(a*c),det=det)).to_csv(out/f'info_{key}_{d}.csv',index=False)
    df=pd.DataFrame(rows,columns='unit sample item dimension level slope'.split())
    df['increment']=df.groupby(['unit','sample','item','dimension']).slope.diff()
    df.to_csv(out/'slopes.csv',index=False)
    return df
