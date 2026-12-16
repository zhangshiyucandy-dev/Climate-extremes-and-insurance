from prepare import DATA,TABLE,KEY,np,pd,stars
def residualize(data, cols):
    v=data[cols].astype(float)
    for _ in range(500):
        for k in KEY:
            v-=v.groupby(data[k]).transform('mean')
        if v.groupby(data[KEY[0]]).mean().abs().to_numpy().max()<1e-10:
            return v
    raise RuntimeError('Fixed effects did not converge')


def state_fit(data, outcome, terms):
    """Exact two-way FE with city-clustered CR1, counting the intercept once."""
    reg=data[KEY+[outcome]+terms].replace([np.inf,-np.inf],np.nan).dropna().sort_values(KEY).reset_index(drop=True)
    y,x=np.split(residualize(reg,[outcome]+terms).to_numpy(),[1],axis=1)
    beta,_,rank,_=np.linalg.lstsq(x,y.ravel(),rcond=None)
    assert rank==len(terms)
    scores=pd.DataFrame(x*(y.ravel()-x@beta)[:,None]).groupby(reg[KEY[0]]).sum()
    n,g=len(reg),len(scores)
    # After city indicators, count only independent year indicators.
    years=pd.get_dummies(reg['year'],drop_first=True,dtype=float)
    rank_fe=g+np.linalg.matrix_rank(years-years.groupby(reg[KEY[0]]).transform('mean'))
    df=n-rank_fe-rank
    assert df>0 and g>1
    influence=scores.to_numpy()@np.linalg.inv(x.T@x)
    cov=(influence.T@influence)*(g/(g-1))*((n-1)/df)
    return beta,cov,dict(nobs=n,cities=g,years=years.shape[1]+1)


def contrast_fit(data,outcome,terms):
    beta,cov,meta=state_fit(data,outcome,terms)
    return pd.DataFrame({'term':terms,'coef':beta}),cov,terms,meta


def states(label='Mean'):
    flags=pd.read_csv(DATA/f'high_exposure_{label}.csv')
    panel=pd.read_csv(DATA/'insurance_climate.csv')
    d=panel.merge(flags,on=KEY,validate='1:1').sort_values(KEY)
    d['insurance_depth_calc']=d.insurance_depth_calculated
    d['LossRatio']=d.claim_ratio
    for k,f in zip(['Hot','Wet','Wind'],['heat_new','precipitation_new','wind_new']):
        d[k]=d[f].astype(float)
    d['CompoundCount']=d.count_new
    d['Any']=d.count_new.ge(1).astype(float)
    d['Single']=d.count_new.eq(1).astype(float)
    d['Multi']=d['Compound']=d.count_new.ge(2).astype(float)
    high=d.LossRatio>d.groupby(KEY[0]).LossRatio.transform('quantile',q=.8)
    y=high.astype(float).where(d.LossRatio.notna())
    d['HighClaim_city_p80']=y
    d['is_consecutive_lag']=d.groupby(KEY[0]).year.diff().eq(1)
    d['HighClaim_lag']=d['L1_HighClaim_city_p80']=d.groupby(KEY[0]).HighClaim_city_p80.shift().where(d.is_consecutive_lag)
    return d


def estimate_transitions():
    d=states()
    import core
    rows=[]
    terms=['Any','Multi','ln_pc_gdp','ln_population']
    for risk,subset in [('all',d),('entry',d[d.HighClaim_lag==0]),('persistence',d[d.HighClaim_lag==1])]:
        reg=subset.dropna(subset=['HighClaim_city_p80']+terms)
        fit,cov,names,meta=contrast_fit(reg,'HighClaim_city_p80',terms)
        for label,w in zip(['Single − None','Compound − None','Compound − Single'],[[1,0],[1,1],[0,1]]):
            info=core.lincom(fit.coef.to_numpy(),cov,np.array(w+[0,0]))
            rows.append(dict(risk=risk,contrast=label,**info,**meta))
    result=pd.DataFrame(rows)
    result['stars']=stars(result.p_value)
    result.to_csv(TABLE/'Table_S3.csv',index=False)


if __name__=='__main__':
    estimate_transitions()
