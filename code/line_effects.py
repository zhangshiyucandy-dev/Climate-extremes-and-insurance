from prepare import KEY,DATA,TABLE,R,load,pd,np,stars
import line_base as b,bootstrap as boot,pooled,line_models,combinations,groups

def line_panel():
    raw=load('lines')
    raw['canonical_city_name']=raw.city_name_norm.map(load('crosswalk').set_index('city_name_norm').canonical)
    assert raw.canonical_city_name.notna().all()
    return raw

def main():
    raw=line_panel()
    lines=boot.LINES
    within=[]; full=[]
    controls=load('controls').rename(columns={'city_name_norm':'canonical_city_name'})
    keys=['canonical_city_name','year']
    for spec in ['Main','Local P75','Local P80','P75','P85']:
        version=spec.replace(' ','_') if spec.startswith('Local') else 'Mean'
        flags=pd.read_csv(DATA/f'high_exposure_{version}.csv').rename(columns={'city_name_norm':keys[0],'count_new':'CompoundCount'})
        linked=raw.merge(flags,on=keys,how='left',validate='m:1')
        assert linked.CompoundCount.notna().all()
        p=b.construct_panel(linked,lines)
        if spec in ('P75','P85'):
            cutoff=p.groupby(['city_id','line']).loss_ratio.transform('quantile',q=int(spec[1:])/100)
            p['high_claim']=p.loss_ratio.gt(cutoff).astype('f8')
        full.append(pooled.fit_pooled(b,p,lines,spec)[0])
        p=p.merge(linked[['city_name_norm','year','line','canonical_city_name','heat_new','precipitation_new','wind_new']],on=KEY+['line'],validate='1:1')
        p=p.merge(controls,on=keys,how='left',validate='m:1')
        within.extend(line_models.fit_line_model(b,p,line,spec) for line in lines)
        if spec=='Main': primary=p
    for label,h,r,w,_ in groups.COMBOS:
        primary[groups.TERM[label]]=(primary.heat_new.eq(h)&primary.precipitation_new.eq(r)&primary.wind_new.eq(w)).astype(float)
    combo=combinations.estimate(groups,primary,['Enterprise property','Agriculture'])[0]
    combo=combo[combo.insurance_line.isin(boot.TARGET_LINES)]
    for n,d in enumerate([pd.DataFrame(within),pd.concat(full),combo],4):
        for col in list(d):
            if col.endswith('p_value'):d[col[:-7]+'significance']=stars(d[col])
        d.to_csv(TABLE/f'Table_S{n}.csv',index=False)
        print(n,len(d),flush=True)
    rng=np.random.default_rng(boot.SEED)
    rows=[]
    for line in boot.TARGET_LINES:
        sample=primary[primary.line==line].dropna(subset=boot.CONTROLS).copy()
        sample[boot.STATE_TERMS]=sample[[groups.TERM[groups.LONG_NAMES[k]] for k in boot.STATES]]
        beta,draws=boot.bootstrap_composition(sample,rng)
        np.testing.assert_allclose(beta,combo[combo.insurance_line==line].coefficient,atol=1e-6)
        for state,value,draw in zip(boot.STATES,beta,draws.T):
            rows.append([line,state,value,*np.quantile(draw,[.025,.25,.5,.75,.975]),boot.N_BOOT,boot.SEED])
        print(line,len(sample),flush=True)
    pd.DataFrame(rows,columns=['line','state','point','p025','q1','median','q3','p975','B','seed']).to_csv(R/'Figure_4_bootstrap.csv',index=False)

if __name__=='__main__':main()
