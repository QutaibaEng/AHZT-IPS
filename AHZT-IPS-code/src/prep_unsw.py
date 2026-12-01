

from config import DATA
import pandas as pd, numpy as np, sys
raw=DATA + 'unsw_raw/'
cols=pd.read_csv(raw+'NUSW-NB15_features.csv',encoding='latin1')['Name'].str.strip().str.lower().tolist()
dfs=[pd.read_csv(raw+f'UNSW-NB15_{i}.csv',header=None,names=cols,low_memory=False,encoding='utf-8-sig') for i in range(1,5)]
df=pd.concat(dfs,ignore_index=True)
df['attack_cat']=df['attack_cat'].fillna('Normal').astype(str).str.strip().replace({'Backdoors':'Backdoor','':'Normal'})
for c in ['sport','dsport']:
    df[c]=pd.to_numeric(df[c],errors='coerce')
for c in ['ct_flw_http_mthd','is_ftp_login','ct_ftp_cmd']:
    df[c]=pd.to_numeric(df[c],errors='coerce').fillna(0)
df['day']=pd.to_datetime(df['stime'],unit='s').dt.date


print(df.shape); print(df.groupby('day').size())
print(pd.crosstab(df['attack_cat'],df['day']))
print(df.isna().sum()[df.isna().sum()>0])
df.to_parquet(DATA + 'unsw.parquet')
