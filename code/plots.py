from prepare import DATA,TABLE,RAW,FREQ,INPUT,OUT,R,np,pd,load
import geopandas as gpd
import map_tools as geo
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from functools import lru_cache

mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':10,'pdf.fonttype':42})
teal='#378c89'
plum='#8066a3'

def save(fig,n):
    fig.savefig(OUT/f'Figure_{n}.png',dpi=600,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print('Rendered',n)

@lru_cache
def boundaries():
    cities,provinces=[gpd.read_file(INPUT/(k+'.gpkg')) for k in ['cities','provinces']]
    return geo,cities,provinces

def atlas(ax,values,title,cmap,unit,limits=None,province=False):
    geo,cities,provinces=boundaries()
    shape=(provinces if province else cities).copy()
    code=shape['省代码'].astype(int) if province else shape.city_code
    shape['value']=code.map(values)
    assert shape.value.notna().any()
    norm=mpl.colors.Normalize(*(limits or (values.min(),values.max())))
    colors=mpl.colormaps.get_cmap(cmap)
    shape.plot(column='value',cmap=colors,norm=norm,ax=ax,edgecolor='white',linewidth=.14,
               missing_kwds={'color':'#eee','edgecolor':'#999','hatch':'////'})
    provinces.boundary.plot(ax=ax,color='#526173',linewidth=.34)
    geo.setup_china(ax)
    geo.draw_south_china_sea_inset(ax,provinces,shape,column='value',cmap=colors,norm=norm,bounds=(.84,.025,.16,.24))
    ax.set_title(title)
    fig=ax.get_figure()
    fig.colorbar(mpl.cm.ScalarMappable(norm,cmap=colors),ax=ax,orientation='horizontal',shrink=.73,pad=.015,aspect=32,label=unit)

def forest(ax,d,title):
    d=d.sort_values('estimate')
    y=np.arange(len(d))
    ax.errorbar(d.estimate,y,xerr=[d.estimate-d.lo,d.hi-d.estimate],fmt='o',color=teal,ecolor='#566578',capsize=4)
    ax.set_yticks(y,d.insurance_line)
    ax.axvline(0,color='#999',lw=1,ls='--')
    ax.set_title(title)
    ax.set_xlabel('Difference in probability (p.p.)')
    ax.grid(axis='x',alpha=.16)

def lines():
    a=pd.read_csv(TABLE/'Table_S4.csv').query("exposure_definition=='Main'").rename(
        columns={'coefficient_pp':'estimate','ci_low_pp':'lo','ci_high_pp':'hi'})
    b=pd.read_csv(TABLE/'Table_S5.csv').query("exposure_definition=='Main' and panel=='Panel A'").rename(
        columns={'differential_estimate':'estimate','ci_lower':'lo','ci_upper':'hi'})
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for ax,d,title in zip(axes,[a,b],['a   Compound − None','b   Focal line relative to the other nine']):
        forest(ax,d,title)
    save(fig,'S10')
    # Panel 4a is descriptive: equal weight per city with >=3 None years
    # and >=1 Compound year, not the controlled contrast shown in S10.
    canonical=load('crosswalk').set_index('city_name_norm').canonical
    x=load('lines').dropna()
    x=x[x.line.isin(a.insurance_line)].copy()
    x.city_name_norm=x.city_name_norm.map(canonical)
    x=x.merge(pd.read_csv(DATA/'high_exposure_Mean.csv'),on=['city_name_norm','year'],how='left',validate='many_to_one')
    assert x.count_new.notna().all()
    keys=['line','city_name_norm']
    x=x[x.groupby(keys).loss_ratio.transform('size')>=5].copy()
    x['high']=x.loss_ratio>x.groupby(keys).loss_ratio.transform('quantile',q=.80)
    g=x.groupby(keys+[x.count_new.clip(upper=2)]).high.agg(['size','mean']).unstack()
    pairs=g[(g['size'][0]>=3)&(g['size'][2]>=1)]['mean'][[0,2]].copy()
    obs=pairs.groupby(level=0).mean()*100
    obs.columns=['none','compound']
    obs['n_city']=pairs.groupby(level=0).size()
    obs['gap']=obs.compound-obs.none
    obs=obs.sort_values('gap',ascending=False).reset_index()
    obs.to_csv(R/'Figure_4a.csv',index=False)
    return obs

def province_data():
    old=load('context').set_index('province_code')
    keys=pd.read_csv(DATA/'high_exposure_Mean.csv').merge(load('city_climate_1981_2023')[['city_name_norm','year','city_code']],on=['city_name_norm','year'],validate='1:1')
    assert len(keys)==7843
    province=keys.city_code//10000*10000
    old['compound_high_frequency_pct']=keys.count_new.ge(2).groupby(province).mean()*100
    old.to_csv(R/'province_metrics.csv')
    for i,(col,line,flag) in enumerate([('agriculture_absolute','Agriculture','agriculture_coverage_adequate'),('enterprise_absolute','Enterprise property','enterprise_property_coverage_adequate')],11):
        # Rank only regions with all three displayed values, as in the submitted panels.
        d=old[old[flag].eq(True)].dropna(
            subset=[col,line+'_plot_trend','compound_high_frequency_pct']
        ).sort_values(col)
        d.to_csv(R/f'Figure_S{i}.csv')
        fig,axes=plt.subplots(1,3,figsize=(13,8),sharey=True,layout='constrained')
        factor=10 if i==11 else 1
        unit='billion CNY' if i==11 else '100 million CNY'
        for ax,k,title in zip(axes,[col,line+'_plot_trend','compound_high_frequency_pct'],[f'Economic base ({unit})','Premium share trend (pp/year)','Compound exposure (%)']):
            ax.scatter(d[k]/factor if k==col else d[k],d.province_en,color=teal)
            ax.set_title(title)
        fig.suptitle(line+' insurance')
        save(fig,'S'+str(i))
    return old

def fig4(a,d):
    boot=pd.read_csv(R/'Figure_4_bootstrap.csv')
    fig=plt.figure(figsize=(14,12),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1,1.12])
    left=fig.add_subplot(grid[0,0])
    y=np.arange(len(a))
    for v,label,color in [(a.none,'None',teal),(a.compound,'Compound',plum)]:
        left.scatter(v,y,label=label,color=color,s=49)
    left.hlines(y,a.none,a.compound,color='#abb6bf',zorder=0)
    left.set_yticks(y,a.line)
    left.invert_yaxis()
    left.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2)
    left.set_title('a   High-claim probability by insurance line')
    left.set_xlabel('Observed high-claim probability (%)')
    right=grid[0,1].subgridspec(2,1)
    for i,line in enumerate(['Agriculture','Enterprise property']):
        ax=fig.add_subplot(right[i])
        sub=boot[boot.line==line]
        boxes=[dict(label=row.state,med=row.median,q1=row.q1,q3=row.q3,whislo=row.p025,whishi=row.p975) for row in sub.itertuples()]
        ax.bxp(boxes,showfliers=False,patch_artist=True,boxprops={'facecolor':'#b7d9d5'})
        ax.scatter(range(1,8),sub.point,color=plum,s=16,zorder=4)
        ax.axhline(0,color='grey',ls=':')
        ax.set_title(('b   ' if not i else '')+line+' insurance')
        ax.set_ylabel('Difference (p.p.)')
        ax.set_ylim(min(-5,boot.p025.min()-1),boot.p975.max()+2)
        ax=fig.add_subplot(grid[1,i])
        metric=['agriculture_absolute','enterprise_absolute'][i]
        top=d[metric].nlargest(10).index
        trend=d[line+'_plot_trend']
        limit=trend.abs().max()
        atlas(ax,trend,['c   ','d   '][i]+line+' insurance','BrBG','Premium share trend (p.p. per year)',(-limit,limit),True)
        provinces=boundaries()[2].copy()
        provinces.index=provinces['省代码'].astype(int)
        provinces.loc[top].boundary.plot(ax=ax,color='black',linewidth=1.1)
        freq=d.compound_high_frequency_pct.dropna()
        pt=provinces.loc[freq.index].representative_point()
        dots=ax.scatter(pt.x,pt.y,c=freq,cmap='RdPu',s=40,edgecolor='white',zorder=6)
        fig.colorbar(dots,ax=ax,orientation='horizontal',shrink=.73,pad=.05,aspect=32,label='Compound high-exposure frequency (%)')
        ax.legend(handles=[mpl.patches.Patch(facecolor='none',edgecolor='black',label=['Top 10 agricultural scale','Top 10 industrial assets'][i])],loc='lower left',frameon=False)
    save(fig,4)

if __name__=='__main__':
    fig4(lines(),province_data())
