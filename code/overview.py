from prepare import load,stars
from plots import R, DATA, RAW, FREQ, atlas, boundaries, save, plt, pd, np, teal, plum
from descriptive import insurance,climate
local=['TX95p_days','R95p_days','wind_p95_days']
hazards=['Heat','Rainfall','Wind']
periods=['2001–2012','2013–2023']

def market():
    source=insurance.copy()
    source['claim_ratio']=source.claim_paid/source.premium_income.where(source.premium_income>0)
    paired=source.dropna(subset=['premium_income','claim_paid'])
    assert len(paired)==7766
    series=paired.groupby('year')[['premium_income','claim_paid']].sum()/1e6
    quant=source.groupby('year').claim_ratio.quantile([.5,.8,.95]).unstack()*100
    quant.columns=['P50','P80','P95']
    annual=series.join(quant)
    annual.to_csv(R/'Figure_1_annual.csv')
    p=series.groupby(series.index>2012).mean()
    p['loss_ratio']=100*p.claim_paid/p.premium_income
    p.index=periods
    p.to_csv(R/'Figure_1_periods.csv')
    trends=boundaries()[0].build_claim_ratio_trends(source)
    trends.to_csv(R/'Figure_1_loss_trends.csv',index=False)
    return annual,p,trends.set_index('city_code').claim_ratio_slope_pp_per_year


def trends(d):
    assert len(d)==370*23
    rows=[]
    for v in local+FREQ:
        a=d.pivot(index='city_code',columns='year',values=v)
        assert a.notna().all().all() and list(a.columns)==list(range(2001,2024))
        t=a.columns.to_numpy()-2012
        slope=a.to_numpy()@t/(t@t)
        frame=pd.DataFrame({'metric':v,'slope':slope,'zero':a.eq(0).all(axis=1)},index=a.index)
        for label,part in zip(periods,[a.iloc[:,:12],a.iloc[:,12:]]):
            frame[label]=part.mean(axis=1)
        rows.append(frame.reset_index())
    results=pd.concat(rows)
    results.to_csv(R/'Figure_1_S3_climate.csv',index=False)
    results.groupby('metric')[periods].mean().to_csv(R/'climate_periods.csv')
    return results


def frequency(ax,t,v,period_metric,title):
    s=t[t.metric==v].set_index('city_code')
    data=s.slope.mask(s.zero) if v in FREQ else s.slope
    limit=max(.01,data.abs().quantile(.98))
    atlas(ax,data,title,boundaries()[0].CLIMATE_CMAP,'Trend (days per year)',(-limit,limit))
    means=t[t.metric==period_metric][periods].mean()
    inset=ax.inset_axes([0,.05,.25,.20])
    inset.hist(s.slope,bins=17,color=teal)
    inset.set_xticks([s.slope.min(),s.slope.max()],labels=[f'{k:.2f}' for k in [s.slope.min(),s.slope.max()]])
    inset.tick_params(labelsize=7)
    inset.set_yticks([])
    ax.text(.5,-.31,'   ·   '.join(f'{label}: {value:.2f}' for label,value in means.items())+' days/yr',
            ha='center',transform=ax.transAxes,fontsize=10)


def overview(t):
    annual,p,ratio=market()
    fig=plt.figure(figsize=(18,12),layout='constrained')
    grid=fig.add_gridspec(2,6,height_ratios=[1.4,1])
    left=grid[0,:3].subgridspec(3,1,height_ratios=[1,1,.55])
    ax=fig.add_subplot(left[0])
    for col,color,label in [('premium_income','#5b6978','Premium income'),('claim_paid',teal,'Claim payments')]:
        growth=100*np.expm1(np.polyfit(annual.index-2001,np.log(annual[col]),1)[0])
        ax.plot(annual.index,annual[col],marker='o',ms=4,color=color,label=f'{label} | trend: {growth:.1f}% per year')
    ax.set_title('a   Annual premiums and claims')
    ax.set_ylabel('Trillion CNY')
    ax.set_xticks([2001,2005,2009,2013,2017,2021,2023])
    ax.legend(frameon=False)
    ax=fig.add_subplot(left[1])
    for col,color in zip(['P50','P80','P95'],['#758492',teal,'#215a67']):
        ax.plot(annual.index,annual[col],color=color,label=col)
    ax.fill_between(annual.index,annual.P80,annual.P95,color=teal,alpha=.18)
    ax.set_xticks([2001,2005,2009,2013,2017,2021,2023])
    ax.set_title('b   Annual cross-city loss-ratio percentiles')
    ax.set_ylabel('Loss ratio (%)')
    ax.legend(frameon=False,ncol=3)
    ax=fig.add_subplot(left[2])
    ax.axis('off')
    text=[[label,f'{v.premium_income:.2f}',f'{v.claim_paid:.2f}',f'{v.loss_ratio:.1f}%'] for label,v in p.iterrows()]
    text.append(['Change',f'{p.premium_income.iloc[1]/p.premium_income.iloc[0]:.1f}×',
                 f'{p.claim_paid.iloc[1]/p.claim_paid.iloc[0]:.1f}×',f'{p.loss_ratio.diff().iloc[-1]:+.1f} p.p.'])
    ax.table(cellText=text,colLabels=['Period','Premiums (tn CNY)','Claims (tn CNY)','Aggregate loss ratio'],cellLoc='center',bbox=[0,0,1,1],edges='horizontal')
    ax=fig.add_subplot(grid[0,3:])
    atlas(ax,ratio,'c   Loss-ratio trend, 2001–2023',boundaries()[0].INSURANCE_CMAP,'Percentage points per year',(-1.6,1.6))
    inset=ax.inset_axes([.02,.05,.25,.2])
    inset.hist(ratio.dropna(),bins=18,color=plum)
    inset.set_yticks([])
    inset.set_title(f'Median {ratio.median():+.2f}',fontsize=9)
    for i,h in enumerate(hazards):
        cutoff=['≥35 °C','≥50 mm','≥10.8 m/s'][i]
        frequency(fig.add_subplot(grid[1,2*i:2*i+2]),t,local[i],FREQ[i],
                  'def'[i]+f'   {h} trend > local P95\nPeriod means: {cutoff}')
    save(fig,1)
    fig,axes=plt.subplots(2,3,figsize=(18,11),layout='constrained')
    for i,v in enumerate(local+FREQ):
        threshold='> local P95' if i<3 else ['≥35 °C','≥50 mm','≥10.8 m/s'][i-3]
        frequency(axes.flat[i],t,v,v,'abcdef'[i]+f'   {hazards[i%3]} {threshold}')
    save(fig,'S3')


def matrices(d):
    keys=['city_name_norm','year']
    panel=pd.read_csv(DATA/'insurance_climate.csv')
    panel=panel.merge(d[keys+[c for c in d if c not in panel]],on=keys,how='left',validate='one_to_one')
    import loss_matrix as m
    for n,outcome in [('S5','claim_ratio'),('S6','claim_growth_pct')]:
        assert m.CONTROLS==['ln_pc_gdp','ln_population']
        variables=[item['variable'] for item in m.METRICS]
        assert panel[variables].notna().all().all()
        results=m.estimate(panel,outcome)
        results['stars']=stars(results.pvalue)
        results.to_csv(R/f'Figure_{n}.csv',index=False)
        fig,axes=plt.subplots(4,3,figsize=(12,7),layout='constrained',sharex=True)
        lim=max(abs(results.ci_low.min()),abs(results.ci_high.max()))*1.1
        for i,(key,label) in enumerate(m.MATRIX_ROWS):
            for j,h in enumerate(['heat','precip','wind']):
                ax=axes[i,j]
                row=results[(results.hazard==h)&(results.category==key)].iloc[0]
                ax.axvline(0,color='#999',ls='--')
                ax.errorbar(row.effect,0,xerr=row.ci_high-row.effect,fmt='o',capsize=4,color=m.HAZARD_COLORS[h])
                ax.set(xlim=(-lim,lim),ylim=(-1,1),yticks=[])
                ax.text(.5,.78,f'{row.effect:+.2f}{row.stars}',ha='center',transform=ax.transAxes)
                if i==0:
                    ax.set_title(hazards[j]+'   '+['≥35 °C','≥50 mm','≥10.8 m/s'][j])
                if j==0:
                    ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=12)
        fig.supxlabel(('Loss ratio' if n=='S5' else 'Claim growth')+' (p.p. per SD)')
        save(fig,n)


if __name__=='__main__':
    x=load('alternative_metrics')
    panel=climate.merge(x,on=['city_code','year'],validate='one_to_one')
    matrices(panel)
    overview(trends(panel))
