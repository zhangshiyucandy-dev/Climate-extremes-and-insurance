from prepare import INPUT,load
from plots import R, DATA, RAW, FREQ, save, atlas, boundaries, plt, pd, np, teal, plum
climate=load('city_climate_1981_2023').query('year>=2001')
insurance=load('insurance')
insurance=insurance.rename(columns={'city_name':'city_name_norm','insurance_depth_calculated':'insurance_depth'})
insurance=insurance.merge(climate[['city_name_norm','year','city_code']],on=['city_name_norm','year'],validate='one_to_one')
assert len(insurance)==7843


def loss():
    values=load('losses').set_index('year').iloc[:,0]
    values.rename('direct_economic_loss_100m_yuan').to_csv(R/'Figure_S1.csv',index_label='year')
    fig,ax=plt.subplots(figsize=(9,3.6))
    ax.bar(values.index,values,color='#d88879')
    ax.set_ylabel('Natural-disaster direct loss\n(100 million CNY)')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    ax.set_xticks([2004,2008,2012,2016,2020,2023])
    save(fig,'S1')


def growth():
    import gap as source
    stable=source.stable_city_codes(insurance)
    assert len(stable)==322
    annual=source.annual_growth_series(insurance[insurance.city_code.isin(stable)])
    gap=source.fit_city_growth_gap(insurance)
    val='relative_growth_gap_percent_per_year'
    series=gap.set_index('city_code')[val]
    annual.to_csv(R/'Figure_S2b.csv',index=False)
    gap.to_csv(R/'Figure_S2a.csv',index=False)
    fig,(a,b)=plt.subplots(2,1,figsize=(9,9),gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    atlas(a,series,'a   Claims–premium growth gap, 2001–2023',boundaries()[0].INSURANCE_CMAP,'Growth gap (% yr$^{-1}$)',(-3.2,3.2))
    inset=a.inset_axes([.02,.03,.24,.19])
    inset.hist(series,bins=22,color=plum)
    inset.set_title(f'Median {series.median():+.2f}',fontsize=9)
    inset.tick_params(labelsize=8)
    b.bar(annual.year,annual.growth_gap_log_pp,color=np.where(annual.growth_gap_log_pp>0,plum,teal))
    b.axhline(0,lw=.7,color='grey')
    b.set_xticks([2002,2005,2009,2013,2017,2021,2023])
    b.set_title('b   Annual growth gap')
    b.set_ylabel('Growth gap (% yr$^{-1}$)')
    save(fig,'S2')


def intensity():
    d=climate.dropna(subset=RAW+FREQ)
    fig,axes=plt.subplots(1,3,figsize=(17,5.3),layout='constrained')
    result=[]
    for i,(days,excess,title,unit,color) in enumerate(zip(FREQ,RAW,
            ['a   Heat (≥35 °C)','b   Rainfall (≥50 mm)','c   Wind (≥10.8 m s$^{-1}$)'],
            ['°C','mm','m s$^{-1}$ h per wind day'],['Oranges','Blues','BuGn'])):
        vals=[]
        for label,part in [('2001–2023',d),('2001–2012',d[d.year<=2012]),('2013–2023',d[d.year>=2013])]:
            g=part.groupby('city_code')[[days,excess]].sum()
            ratio=g[excess]/g[days].where(g[days]>0)
            result.append(ratio.rename(excess+'_'+label))
            vals.append(ratio)
        atlas(axes[i],vals[0],title,color,'Mean excess ('+unit+')')
        axes[i].set_xlabel('')
        axes[i].text(.5,-.31,'   ·   '.join(f'{label}: {v.mean():.2f}' for label,v in zip(['2001–2012','2013–2023'],vals[1:])),
                     transform=axes[i].transAxes,ha='center')
    pd.concat(result,axis=1).to_csv(R/'Figure_S4.csv')
    save(fig,'S4')


def density():
    prov=load('province_means')
    prov=prov.merge(insurance[['province_name','province_code']].drop_duplicates(),on='province_name',validate='one_to_one')
    assert len(prov)==31
    prov.to_csv(R/'Figure_S13_maps.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    summaries=[]
    for i,(name,unit,cmap) in enumerate([('insurance_density','CNY per capita','BuGn'),('insurance_depth','%','PuRd')]):
        sub=insurance[insurance[name]>0].groupby('year')[name]
        d=pd.DataFrame({'city_mean':sub.mean(),'q25':sub.quantile(.25),'q75':sub.quantile(.75)})
        summaries.append(d.assign(metric=name))
        title=name.replace('_',' ').capitalize()
        atlas(axes[0,i],prov.set_index('province_code')[name+'_long_term_mean'],'ab'[i]+'   '+title,cmap,unit,province=True)
        ax=axes[1,i]
        ax.fill_between(d.index,d.q25,d.q75,color='#d6e7f2',label='P25–P75')
        ax.plot(d.index,d.city_mean,color='#39698c',label='City mean')
        ax.set_title('cd'[i]+'   '+title)
        ax.set_ylabel(unit)
        ax.set_xticks([2001,2005,2009,2013,2017,2021,2023])
        ax.legend(frameon=False)
    pd.concat(summaries).to_csv(R/'Figure_S13_annual.csv')
    save(fig,'S13')


if __name__=='__main__':
    for func in [loss,growth,intensity,density]:
        func()
