from plots import R, DATA, TABLE, RAW, plt, pd, np, atlas, save, teal, plum
from state import states
from prepare import stars
titles=['High-claim probability','Entry','Persistence']
groups=['None','Single','Compound']
colours=['#8193a4','#d3a04d','#a85457']


def fits(fn,n):
    after=fn()
    after=after.replace({'High-pressure':'High-claim probability'})
    after['stars']=stars(after.p_value)
    after.to_csv(R/f'Figure_{n}.csv',index=False)

    return after


def individual():
    import individual as m
    d=states()
    for v in RAW:
        g=d.groupby('city_name_norm')[v]
        d['Z_'+v]=((d[v]-g.transform('mean'))/g.transform('std')).fillna(0)
    def run():
        return pd.concat([m.fit_models(d,k)[0] for k in ['continuous','binary']],ignore_index=True)
    f=fits(run,'S7')
    fig,axes=plt.subplots(3,2,figsize=(11,9),layout='constrained')
    for i,ax in enumerate(axes.T.flat):
        s=f.iloc[3*i:3*i+3]
        ax.axvline(0,color='#aaa',ls='--')
        for j,row in enumerate(s.itertuples()):
            ax.errorbar(row.estimate_pp,2-j,xerr=row.se_pp*1.96,fmt='o',color=row.color,capsize=4,lw=2)
        ax.set_yticks([2,1,0],s.hazard)
        ax.set_ylim(-.55,2.55)
        ax.set_title('abcdef'[i]+'   '+titles[i%3])
        if i%3==2:
            ax.set_xlabel(['Change per within-city SD (p.p.)','High versus non-high exposure (p.p.)'][i//3])
    save(fig,'S7')


def sensitivity():
    import sensitivity as m
    d=states()
    f=fits(lambda:m.estimate_threshold_sensitivity(d),'S9')
    fig,axes=plt.subplots(3,1,figsize=(8,9),sharex=True,layout='constrained')
    for i,ax in enumerate(axes):
        ax.axhline(0,color='#777',ls=':')
        ax.axvline(80,color='#bbb',ls='--')
        for color,(label,g) in zip([teal,plum],f[f.panel=='ABC'[i]].groupby('contrast',sort=False)):
            ax.plot(g.threshold_q,g.estimate_pp,color=color,label=label,marker='o',ms=3)
            ax.fill_between(g.threshold_q,g.ci_low_pp,g.ci_high_pp,color=color,alpha=.16)
        ax.set_title('abc'[i]+'   '+titles[i])
        ax.set_ylabel('Difference (p.p.)')
    axes[0].legend(frameon=False,ncol=2)
    axes[-1].set_xticks(range(70,91,2),[f'P{k}' for k in range(70,91,2)])
    axes[-1].set_xlabel('City-specific loss-ratio percentile cutoff')
    save(fig,'S9')


def observed(d):
    rows=[]
    for title,sub in zip(titles,[d,d[d.HighClaim_lag==0],d[d.HighClaim_lag==1]]):
        for k,g in sub.groupby(sub.count_new.clip(upper=2)):
            x=g.HighClaim_city_p80.dropna()
            n=len(x)
            p=x.mean()
            # Wilson score interval for the unadjusted proportion.
            z=1.96
            centre=(p+z*z/(2*n))/(1+z*z/n)
            half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
            rows.append([title,groups[k],n,int(x.sum()),100*p,100*(centre-half),100*(centre+half)])
    return pd.DataFrame(rows,columns=['outcome','group','N','events','probability','lo','hi'])


def map_panel(ax,d,title):
    codes=d.query('year==2001').set_index('city_name_norm').city_code
    freq=d.groupby('city_name_norm').Compound.mean()*100
    freq.index=freq.index.map(codes)
    atlas(ax,freq,title,'Reds','Compound high-exposure frequency (%)',(0,max(40,freq.max())))
    sample=d[d.HighClaim_city_p80.notna()]
    counts=sample.count_new.clip(upper=2).value_counts().sort_index()
    assert counts.sum()==7766
    sub=ax.inset_axes([.01,.035,.26,.21])
    bars=sub.bar([0,1,2],counts.to_numpy(),color=colours)
    sub.set_xticks([0,1,2],['0','1','≥2'])
    sub.bar_label(bars,fontsize=8)
    sub.set_ylim(0,counts.max()*1.35)
    sub.set_yticks([])
    sub.set_xlabel('High exposures',fontsize=8)


def ladder(ax,obs,steps,i,letter):
    g=obs.iloc[i*3:i*3+3]
    ax.errorbar(range(3),g.probability,yerr=[g.probability-g.lo,g.hi-g.probability],fmt='none',ecolor='#555',capsize=4)
    ax.scatter(range(3),g.probability,c=colours,s=55,zorder=3)
    span=max(5,g.hi.max()-g.lo.min())
    for j,r in enumerate(steps.itertuples()):
        y=g.hi.max()+(.18+.30*j)*span
        ax.plot([j,j,j+1,j+1],[y-.05*span,y,y,y-.05*span],color='black' if r.p_value<.10 else '#999')
        ax.text(j+.5,y+.025*span,f'{r.estimate_pp:+.2f} p.p.  (p={r.p_value:.3f})' if r.p_value>=.001 else f'{r.estimate_pp:+.2f} p.p.  (p<0.001)',ha='center',fontsize=9)
    ax.set_ylim(g.lo.min()-.12*span,g.hi.max()+.8*span)
    ax.set_xlim(-.38,2.38)
    ax.set_xticks(range(3),groups)
    ax.set_ylabel('Observed probability (%)')
    subtitle=['All eligible city-years','Non-high-claim(t−1) → High-claim(t)','High-claim(t−1) → High-claim(t)'][i]
    ax.set_title(letter+'   '+titles[i]+'\n'+subtitle,fontsize=11)


def main():
    d=states()
    obs=observed(d)
    obs.to_csv(R/'Figure_3_observed.csv',index=False)
    f=pd.read_csv(TABLE/'Table_S3.csv')
    fig=plt.figure(figsize=(15,9),layout='constrained')
    grid=fig.add_gridspec(2,6,height_ratios=[1.3,1])
    map_panel(fig.add_subplot(grid[0,:3]),d,'a   Compound exposure, 2001–2023')
    ax=fig.add_subplot(grid[0,3:])
    share=d.groupby('year').HighClaim_city_p80.mean()*100
    share.to_csv(R/'Figure_3b.csv')
    ax.plot(share.index,share,color=teal,marker='o')
    ax.set_title('b   Share of cities in high-claim states')
    ax.set_ylabel('Cities (%)')
    ax.set_xticks([2001,2005,2009,2013,2017,2021,2023])
    for i,risk in enumerate(['all','entry','persistence']):
        ladder(fig.add_subplot(grid[1,2*i:2*i+2]),obs,f[f.risk==risk].iloc[[0,2]],i,'cde'[i])
    save(fig,3)


def baseline():
    import variants as m
    panels=[states('Local_P75'),states('Local_P80')]
    def run():
        result=pd.concat([m.estimate_fe_steps(d,v) for d,v in zip(panels,['p75','p80'])],ignore_index=True)
        return result
    f=fits(run,'S8')
    fig,axes=plt.subplots(4,2,figsize=(13,15),layout='constrained',height_ratios=[1.5,1,1,1])
    for j,d in enumerate(panels):
        obs=observed(d)
        obs.to_csv(R/f'Figure_S8_P{75+5*j}_observed.csv',index=False)
        map_panel(axes[0,j],d,'ab'[j]+f'   Local P{75+5*j}')
        for i in range(3):
            k=6*j+2*i
            ladder(axes[1+i,j],obs,f.iloc[k:k+2],i,'cd'[j]+str(i+1))
    save(fig,'S8')


if __name__=='__main__':
    individual()
    baseline()
    sensitivity()
    main()
