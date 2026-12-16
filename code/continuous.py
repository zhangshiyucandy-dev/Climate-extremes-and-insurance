from prepare import DATA, TABLE, R, INPUT, RAW, KEY, np, pd, stars, load, OUT as PLOTS
from distributions import critical_975
import baseline as b, s1 as s
OUT=R
CNY_PER_INPUT_UNIT=1_000_000

def money(base,panel):
    fit=base.fit_ols_cluster(panel,'claim_ratio',RAW+list(base.CONTROLS))
    idx=[fit['names'].index(v) for v in RAW]
    beta=fit['beta'][idx]
    cov=fit['cov'][np.ix_(idx,idx)]
    d=fit['data'].copy()
    d=d.merge(load('prices')[['year','to_2023_prices']],on='year',how='left',validate='many_to_one')
    assert len(d)==fit['nobs'] and d[['premium_income','claim_paid','to_2023_prices']].notna().all().all()
    np.testing.assert_allclose(d.claim_ratio,d.claim_paid/d.premium_income,atol=1e-8)
    scale=CNY_PER_INPUT_UNIT*d.to_2023_prices/1e9
    a=d[RAW].to_numpy().T@(d.premium_income*scale).to_numpy()
    total=a@beta
    critical = critical_975(fit["cities"] - 1)
    width=critical*np.sqrt(a@cov@a)
    observed=(scale*d.claim_paid).sum()
    result=dict(billion_CNY=total,lower=total-width,upper=total+width,observed=observed,
                percent=100*total/observed,cities=fit['cities'],N=len(d))
    print(result,flush=True)
    pd.DataFrame([result]).to_csv(OUT/'abstract.csv',index=False)
    pd.DataFrame(dict(hazard=RAW,raw_beta=beta,billion_CNY=a*beta)).to_csv(OUT/'money_by_hazard.csv',index=False)


def continuous():
    d=pd.read_csv(DATA/'insurance_climate.csv',float_precision='round_trip')
    a=pd.concat([s.estimate(d,'city_name_norm','City'),s.estimate_loss_ratio_city_trends(d)],ignore_index=True)
    a['stars']=stars(a.pvalue)
    a.to_csv(TABLE/'Table_S1.csv',index=False)
    money(b,d)
    rows=[]
    for lag in [2,3]:
        terms={v:[v]+[f'L{k}_{v}' for k in range(1,lag+1)] for v in RAW}
        model=b.fit_ols_cluster(d,'claim_ratio',sum(terms.values(),[])+list(b.CONTROLS))
        for v,hazard in b.HAZARDS:
            sd=d.groupby(KEY[0])[v].std().mean()
            for k in range(1+lag):
                for kind,subset in [('lag',[terms[v][k]]),('cumulative',terms[v][:k+1])]:
                    coef,se,p=b.linear_combo(model,subset)
                    rows.append(dict(max_lag=lag,panel=kind,hazard=hazard,horizon=k,raw_coefficient=coef,
                                     raw_standard_error=se,within_city_sd=sd,coefficient_pp=coef*100*sd,
                                     standard_error_pp=se*100*sd,pvalue=p,N=model['nobs'],cities=model['cities'],
                                     within_R2=model['within_r2']))
    out=pd.DataFrame(rows)
    out['stars']=stars(out.pvalue)
    out.to_csv(TABLE/'Table_S2.csv',index=False)


def fig2():
    import response as m
    assert m.CONTROLS==['ln_pc_gdp','ln_population']
    d=pd.read_csv(DATA/'insurance_climate.csv',float_precision='round_trip')
    sd={v:m.positive_city_sd(d,v) for v in RAW}
    a=m.estimate_current(d,sd)
    b=m.estimate_lossratio_dynamics(d,sd)
    table=pd.read_csv(TABLE/'Table_S1.csv')
    check=a.merge(table,left_on=['hazard_var','outcome'],right_on=['hazard_variable','outcome'],validate='one_to_one')
    assert len(check)==9
    np.testing.assert_allclose(check.effect,np.where(check.outcome=='claim_ratio',check.coefficient,
                               np.expm1(check.coefficient)*100),atol=1e-7)
    pd.concat([a,b],ignore_index=True).to_csv(R/'Figure_2.csv',index=False)
    m.setup_fonts()
    m.OUT_PNG=PLOTS/'Figure_2.png'
    m.plot_figure(a,b)


def market():
    import market as m
    m.setup_style()
    d=pd.read_csv(DATA/'insurance_climate.csv').rename(columns=dict(zip(RAW,['hot_raw','wet_raw','wind_raw'])))
    d=d.sort_values(['city_code','year']).merge(load('national'),on='year',validate='m:1')
    d['entity']=d.city_code
    for key,col in [('premium','premium_income'),('density','insurance_density'),('depth','insurance_depth_calculated')]:
        logged=np.log(d[col].where(d[col]>0))
        dest='dln_premium_relative' if key=='premium' else 'dln_'+key
        d[dest]=100*logged.groupby(d.entity).diff()-d['dln_national_'+key]
    sd=m.city_mean_within_raw_sd(d)
    scale=m.raw_scale_table(d,'city')
    d.entity=d.entity.astype(str)
    work,terms=m.add_dynamic_regressors(d)
    yearly=[]; cumulative=[]
    for outcome in m.OUTCOME_LABELS:
        model=m.fit_cluster_ols(work,outcome,terms,cluster_column='entity')
        c,u,_=m.extract_results(model,level='city',specification='main_raw',outcome=outcome,scale=scale)
        yearly.extend(c)
        cumulative.extend(u)
    for name,rows,fn,stem in [('S14',yearly,m.plot_city_appendix_yearly_3x3_per_sd,'yearly_3x3'),
                               ('S15',cumulative,m.plot_city_appendix_cumulative_1x3_per_sd,'cumulative_1x3')]:
        df=pd.DataFrame(rows)
        df.to_csv(R/f'Figure_{name}.csv',index=False)
        fn(df,sd,PLOTS)
        (PLOTS/f'Appendix_city_raw_excess_{stem}_per_baseline_sd.png').replace(PLOTS/f'Figure_{name}.png')
    sd.to_csv(R/'market_sd.csv',index=False)


if __name__=='__main__':
    continuous()
    fig2()
    market()
