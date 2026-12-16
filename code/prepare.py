"""Build annual outcomes, calendar lags and exposure categories from the data handoff."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'data'
HERE=ROOT/'output'
DATA,TABLE,R,OUT=[HERE/k for k in ['panels','tables','results','figures']]
for p in [DATA,TABLE,R,OUT]: p.mkdir(exist_ok=True,parents=True)
KEY=['city_name_norm','year']
RAW=['TX35_excess','precip_50mm_excess','wind_10p8_excess']
FREQ=['TX35_days','precip_50mm_days','wind_10p8_days']

def stars(p):
    if np.isscalar(p):
        return '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
    return np.select([p<.01,p<.05,p<.1],['***','**','*'],default='')

def load(name):
    return pd.read_csv(INPUT/(name+'.csv'),float_precision='round_trip')

def prepare():
    x=load('city_climate_1981_2023')
    p=load('insurance').rename(columns={'city_name':KEY[0]})
    p=p.merge(load('controls'),on=KEY,validate='1:1',how='left').merge(x,on=KEY,how='left',validate='1:1').sort_values(KEY)
    assert len(p)==341*23 and p[RAW+FREQ].notna().all().all()
    assert p.groupby(KEY[0]).year.diff().dropna().eq(1).all()
    p['claim_ratio']=p.claim_paid/p.premium_income.where(p.premium_income>0)
    p['ln_claim_paid']=np.log(p.claim_paid.where(p.claim_paid>0))
    p['ln_premium']=np.log(p.premium_income.where(p.premium_income>0))
    p['claim_growth_pct']=100*p.groupby(KEY[0]).ln_claim_paid.diff()
    p['trend_year']=p.year-2001
    for k in (1,2,3):
        p[[f'L{k}_{v}' for v in RAW]]=p.groupby(KEY[0])[RAW].shift(k)
    p.to_csv(DATA/'insurance_climate.csv',index=False)
    for label,q in [('Mean',None),('Local_P75',.75),('Local_P80',.8)]:
        cut=p.groupby(KEY[0])[RAW].mean() if q is None else x[x.year<=2010].groupby(KEY[0])[RAW].quantile(q)
        t=cut.reindex(p[KEY[0]])
        assert t.notna().all().all()
        flags=p[KEY].copy()
        flags[['heat_new','precipitation_new','wind_new']]=(p[RAW]>t.to_numpy()) & (p[RAW]>0)
        flags['count_new']=flags.iloc[:,2:].sum(axis=1)
        flags.to_csv(DATA/f'high_exposure_{label}.csv',index=False)
    print('Insurance panel:',len(p),'valid ratios:',p.claim_ratio.count())

if __name__=='__main__':
    prepare()
