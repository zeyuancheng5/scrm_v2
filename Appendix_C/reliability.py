"""C1. Each row uses its own calibration and joint posterior moments."""
import pandas as pd
from pathlib import Path
def table():
    df=pd.read_csv(Path(__file__).parent/'results/moments.csv')
    df['reliability']=df.eap_var/(df.eap_var+df.mean_posterior_var)
    return df.pivot(index=['unit','J'],columns='dimension',values='reliability').sort_index(ascending=[True,False])
if __name__=='__main__':print(table().round(3))
