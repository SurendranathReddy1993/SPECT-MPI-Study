import argparse, json, hashlib, platform, warnings, itertools, logging
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels.api as sm
import statsmodels
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
rng=np.random.default_rng(20261103)
B=5000
OUT=BASE/'results'; T=OUT/'tables'; F=OUT/'figures'
for d in [T,F,OUT/'logs']:d.mkdir(parents=True,exist_ok=True)
logging.basicConfig(filename=OUT/'logs'/'execution.log',level=logging.INFO,force=True)
def save(rows,name):
    q=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    q.to_csv(T/(name+'.csv'),index=False)
    return q

def holm(p):
    p=np.array(p,float);ans=np.full(len(p),np.nan);v=np.isfinite(p);pv=p[v];m=len(pv)
    if m:
        ix=np.argsort(pv);a=np.empty(m);a[ix]=np.minimum(1,np.maximum.accumulate(pv[ix]*(m-np.arange(m))));ans[v]=a
    return ans

def arrays(*xs):
    a=np.column_stack([np.asarray(x,float) for x in xs]);return a[np.isfinite(a).all(axis=1)]
def rc(a,b):
    a=stats.rankdata(a,axis=-1);b=stats.rankdata(b,axis=-1)
    a=a-a.mean(axis=-1,keepdims=True);b=b-b.mean(axis=-1,keepdims=True)
    den=np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
    return np.divide((a*b).sum(axis=-1),den,out=np.full(den.shape,np.nan),where=den>0)
def ci(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return np.percentile(x,[2.5,97.5]) if len(x)>=max(100,int(.8*B)) else [np.nan,np.nan]
def corr(x,y):
    a=arrays(x,y);n=len(a)
    if n<5:return dict(n=n,rho=np.nan,ci_low=np.nan,ci_high=np.nan,p=np.nan,bootstrap_valid=0)
    x,y=a.T;r=float(rc(x,y));idx=rng.integers(n,size=(B,n));bs=rc(x[idx],y[idx]);lo,hi=ci(bs)
    perm=np.argsort(rng.random((B,n)),axis=1);null=rc(np.broadcast_to(x,(B,n)),y[perm]);p=(1+np.sum(np.abs(null)>=abs(r)-1e-12))/(B+1)
    return dict(n=n,rho=r,ci_low=lo,ci_high=hi,p=p,bootstrap_valid=int(np.isfinite(bs).sum()),resamples=B)
def delta(x,y,z):
    a=arrays(x,y,z);n=len(a)
    if n<5:return dict(n=n,delta=np.nan,ci_low=np.nan,ci_high=np.nan,p_approx=np.nan)
    x,y,z=a.T;r1=float(rc(x,y));r2=float(rc(x,z));d=r2-r1;i=rng.integers(n,size=(B,n));bs=rc(x[i],z[i])-rc(x[i],y[i]);lo,hi=ci(bs);bs=bs[np.isfinite(bs)]
    return dict(n=n,rho_reference=r1,rho_comparison=r2,delta=d,ci_low=lo,ci_high=hi,p_approx=(1+np.sum(np.abs(bs-d)>=abs(d)))/(len(bs)+1),bootstrap_valid=len(bs),method='Approximate centered bootstrap; not exact; no label-swap assumption')
def summaries(x,prefix=''):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return {prefix+'n':0}
    return {prefix+k:v for k,v in dict(n=len(x),mean=x.mean(),sd=x.std(ddof=1) if len(x)>1 else np.nan,median=np.median(x),q1=np.percentile(x,25),q3=np.percentile(x,75)).items()}
def paired(x,y):
    a=arrays(x,y);x,y=a.T;d=y-x;n=len(d)
    out=dict(n=n,**summaries(d,'signed_'),**summaries(abs(d),'absolute_'),**summaries(100*abs(d)/x,'absolute_pct_'))
    if n<5:return out
    i=rng.integers(n,size=(B,n));lo,hi=ci(np.median(d[i],axis=1));out.update(median_difference_ci_low=lo,median_difference_ci_high=hi)
    se=d.std(ddof=1)/np.sqrt(n);t=stats.t.ppf(.975,n-1);out.update(mean_difference_ci_low=d.mean()-t*se,mean_difference_ci_high=d.mean()+t*se,p_wilcoxon=stats.wilcoxon(d).pvalue if np.any(d) else 1.)
    return out

def icc(a):
    n=a.shape[-2];g=a.mean(axis=-1,keepdims=True);m=a.mean(axis=-2,keepdims=True);grand=a.mean(axis=(-2,-1),keepdims=True)
    msr=2*((g-grand)**2).sum(axis=(-2,-1))/(n-1);msc=n*((m-grand)**2).sum(axis=(-2,-1));mse=((a-g-m+grand)**2).sum(axis=(-2,-1))/(n-1)
    den=msr+mse+2*(msc-mse)/n
    return np.divide(msr-mse,den,out=np.full(np.shape(den),np.nan),where=np.abs(den)>1e-14)
def agreement(x,y,name):
    a=arrays(x,y);n=len(a);d=a[:,1]-a[:,0];m=a.mean(axis=1);i=rng.integers(n,size=(B,n));bs=d[i];means=bs.mean(axis=1);sds=bs.std(axis=1,ddof=1)
    bias=d.mean();sd=d.std(ddof=1);lo,hi=bias-1.96*sd,bias+1.96*sd
    out=dict(agreement_n=n,bias=bias,loa_low=lo,loa_high=hi)
    for label,v in [('bias',means),('loa_low',means-1.96*sds),('loa_high',means+1.96*sds)]:out[label+'_ci_low'],out[label+'_ci_high']=ci(v)
    fit=sm.OLS(d,sm.add_constant(m)).fit();slci=fit.conf_int()[1];out.update(proportional_slope=fit.params[1],slope_ci_low=slci[0],slope_ci_high=slci[1],slope_p=fit.pvalues[1])
    ib=icc(a[i]);out.update(icc_A1=float(icc(a)),icc_ci_low=ci(ib)[0],icc_ci_high=ci(ib)[1],icc_bootstrap_valid=int(np.isfinite(ib).sum()))
    fig,ax=plt.subplots(figsize=(5,4));ax.scatter(m,d);ax.axhline(bias,color='black');ax.axhline(lo,color='red',ls='--');ax.axhline(hi,color='red',ls='--');ax.set(xlabel='Pair mean',ylabel='Second minus first',title=name);fig.tight_layout();fig.savefig(F/(name+'.png'));plt.close(fig)
    return out

def model(frame,outcome,predictors,label,cov_type='HC3'):
    m=frame[[outcome]+predictors].replace([np.inf,-np.inf],np.nan).dropna();X=sm.add_constant(m[predictors],has_constant='add');n=len(m)
    if n<=X.shape[1]+2 or np.linalg.matrix_rank(X)!=X.shape[1]:return [],[]
    fit=sm.OLS(m[outcome],X).fit(cov_type=cov_type,use_t=True);c=fit.conf_int();inf=fit.get_influence();rows=[]
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    for j,v in enumerate(X.columns):rows.append(dict(model=label,covariance=cov_type,n=n,variable=v,beta=fit.params[v],ci_low=c.loc[v,0],ci_high=c.loc[v,1],p=fit.pvalues[v],R2=fit.rsquared,VIF=variance_inflation_factor(X.values,j) if j else np.nan))
    infl=[dict(model=label,patient=str(frame.loc[idx,'Patient']),leverage=inf.hat_matrix_diag[k],cooks_distance=inf.cooks_distance[0][k]) for k,idx in enumerate(m.index)]
    fig,ax=plt.subplots(1,2,figsize=(9,4));ax[0].scatter(fit.fittedvalues,fit.resid);ax[0].axhline(0);ax[0].set(xlabel='Fitted',ylabel='Residual');sm.qqplot(fit.resid,line='s',ax=ax[1]);fig.suptitle(label);fig.tight_layout();fig.savefig(F/('diagnostics_'+label+'.png'));plt.close(fig)
    return rows,infl

def main():
    source=BASE/'initial-Xis.xlsx';df=pd.read_excel(source,sheet_name='Final');raw=df.copy()
    if df.Patient.isna().any() or df.Patient.duplicated().any():raise ValueError('Missing or duplicate patient IDs')
    required=['Patient','Age','Sex(1=M)','BMI','Real_reast_RPP','RPP_rest','CT_BCIS_JS']+[f'{e}_{t}_{s}' for e in ['sMBF','rMBF','MFR'] for t in ['TOT','LAD','LCX','RCA'] for s in ['IQ','IQ_AC']]+[f'{e}_TOT_IQ2' for e in ['sMBF','rMBF','MFR']]
    missing=set(required)-set(df.columns)
    if missing:raise ValueError('Missing columns: '+str(missing))
    nums=[c for c in df if any(c.startswith(e+'_') for e in ['sMBF','rMBF','MFR'])]+[c for c in ['Age','Sex(1=M)','BMI','Real_reast_RPP','RPP_rest','RPP_stress','Rest_HR','Rest_Sys_Hgmm','Rest_Dia_Hgmm','Stress_HR','Stress_Sys_Hgmm','Stress_Dia_Hgmm'] if c in df]+['CT_BCIS_JS']
    audit=[]
    for c in nums:
        v=pd.to_numeric(df[c],errors='coerce');bad=df[c].notna()&v.isna()
        for idx in df.index[bad]:audit.append(dict(patient=df.loc[idx,'Patient'],variable=c,original=str(df.loc[idx,c])))
        df[c]=v
    save(audit,'00_coercion_audit');qc=[]
    for c in nums:
        a=df[c];qc.append(dict(variable=c,missing=int(a.isna().sum()),zero=int(a.eq(0).sum()),negative=int(a.lt(0).sum()),infinite=int(np.isinf(a).sum())))
    save(qc,'01_numeric_QC')
    # Nonpositive flows are flagged and unavailable for flow inference/ratios, never silently abs-transformed.
    for c in nums:
        df[c]=df[c].where(np.isfinite(df[c]))
        if c.startswith(('sMBF_','rMBF_','MFR_')):df[c]=df[c].where(df[c]>0)
    # Use consistent derived MFR for before/after comparisons. Preserve source and audit discrepancies.
    deriv=[];mf_audit=[]
    for suffix in ['IQ','IQ_AC','IQ2']:
        for t in ['TOT','LAD','LCX','RCA']:
            s,r,f=[f'{e}_{t}_{suffix}' for e in ['sMBF','rMBF','MFR']]
            if s in df and r in df and f in df:
                calc=df[s]/df[r]
                for idx in df.index[df[f].notna()&calc.notna()]:mf_audit.append(dict(patient=df.loc[idx,'Patient'],variable=f,supplied=df.loc[idx,f],derived=calc.loc[idx],difference=calc.loc[idx]-df.loc[idx,f]))
                # Preserve original MFR for agreement/AC analyses; consistently derive RPP baseline separately.
    save(mf_audit,'02_MFR_consistency')
    elig=df.Real_reast_RPP.eq(1)&df.RPP_rest.gt(0)&np.isfinite(df.RPP_rest)
    rpp_available=df.RPP_rest.notna()&df.RPP_rest.gt(0)&np.isfinite(df.RPP_rest)
    new={}
    for method,suff in [('NAC',''),('AC','_AC')]:
        r=df['rMBF_TOT_IQ'+suff];s=df['sMBF_TOT_IQ'+suff];ok=elig&r.gt(0)&np.isfinite(r)
        adj=r.where(ok).copy();high=ok&df.RPP_rest.gt(9000);adj.loc[high]=r.loc[high]*9000/df.loc[high,'RPP_rest']
        new['rMBF_'+method+'_RPP']=adj;new['MFR_'+method+'_RPP']=s/adj;new['MFR_'+method+'_baseline']=s/r
    names=list(new);df=pd.concat([df.drop(columns=names,errors='ignore'),pd.DataFrame(new,index=df.index)],axis=1).copy()
    assert df.loc[~elig,['rMBF_NAC_RPP','rMBF_AC_RPP']].isna().all().all()
    df.to_csv(OUT/'analysis_dataset.csv',index=False)
    flags=pd.DataFrame({'Patient':df.Patient,'RPP_eligible':elig,'AC_pair':df[['sMBF_TOT_IQ','sMBF_TOT_IQ_AC']].notna().all(axis=1),'CT_available':df.CT_BCIS_JS.notna()})
    flags.to_csv(T/'03_patient_cohort_membership.csv',index=False)
    observed={'analysable':len(df),'AC':int(flags.AC_pair.sum()),'BMI_AC':int((flags.AC_pair&df.BMI.notna()).sum()),'CT':int(flags.CT_available.sum()),'AC_CT':int((flags.AC_pair&flags.CT_available).sum()),'RPP':int(elig.sum())}
    expected={'analysable':55,'AC':49,'BMI_AC':45,'CT':54,'AC_CT':48,'RPP':29}
    save([dict(cohort=k,observed=v,expected=expected[k],matches=v==expected[k]) for k,v in observed.items()],'04_validation')
    print('Validation:',observed,flush=True)
    save([dict(variable=c,**summaries(df[c])) for c in nums],'05_descriptives')
    save([dict(variable=c,category=str(v),n=int(n),percent=100*n/len(df)) for c in ['Sex(1=M)','Real_reast_RPP','DM','HTN','DLD','Smoking'] if c in df for v,n in df[c].value_counts(dropna=False).items()],'06_categorical')
    save([dict(variable=c,missing_n=int(raw[c].isna().sum()),available_n=int(raw[c].notna().sum())) for c in raw],'07_missingness')
    save(pd.DataFrame({'Patient':df.Patient,'missing_count':raw.isna().sum(axis=1)}),'08_patient_missingness')
    rep=[];ac=[]
    for e in ['sMBF','rMBF','MFR']:
        x=df[e+'_TOT_IQ'];y=df[e+'_TOT_IQ2'];rep.append(dict(endpoint=e,**paired(x,y),**agreement(x,y,'repeat_'+e)))
        z=df[e+'_TOT_IQ_AC'];ac.append(dict(endpoint=e,**paired(x,z),**summaries(x[z.notna()],'NAC_'),**summaries(z[x.notna()],'AC_'),**agreement(x,z,'AC_'+e)))
    save(rep,'09_repeatability');save(ac,'10_AC_global');print('Agreement analyses done',flush=True)
    rpp=[];groups=[];changes=[];deltas=[];reg=[];infl=[]
    for stage,c in [('before','rMBF_TOT_IQ'),('after','rMBF_NAC_RPP')]:
        m=df.loc[elig,['RPP_rest',c]].dropna();rpp.append(dict(stage=stage,**corr(m.RPP_rest,m[c])))
        a=m.loc[m.RPP_rest<=9000,c].values;b=m.loc[m.RPP_rest>9000,c].values
        rec=dict(stage=stage,**summaries(a,'low_'),**summaries(b,'high_'),p_mannwhitney=stats.mannwhitneyu(a,b).pvalue)
        ii=rng.integers(len(a),size=(B,len(a)));jj=rng.integers(len(b),size=(B,len(b)));lo,hi=ci(np.median(a[ii],axis=1)-np.median(b[jj],axis=1));rec.update(median_difference_low_minus_high=np.median(a)-np.median(b),ci_low=lo,ci_high=hi);groups.append(rec)
        temp=df.loc[elig].copy();temp['RPP_per1000']=temp.RPP_rest/1000
        rr,ii=model(temp,c,['RPP_per1000'],'RPP_'+stage+'_HC3');reg+=rr;infl+=ii
        rr,_=model(temp,c,['RPP_per1000'],'RPP_'+stage+'_conventional',cov_type='nonrobust');reg+=rr
    for ep,before,after in [('rMBF','rMBF_TOT_IQ','rMBF_NAC_RPP'),('MFR','MFR_NAC_baseline','MFR_NAC_RPP')]:
        for group,mask in [('eligible',elig),('high_RPP',elig&df.RPP_rest.gt(9000))]:changes.append(dict(endpoint=ep,group=group,**paired(df.loc[mask,before],df.loc[mask,after])))
        m=df.loc[elig,[before,after]].dropna();fig,ax=plt.subplots();ax.plot([0,1],m.values.T,alpha=.5,marker='o');ax.set(xticks=[0,1],xticklabels=['Before','After'],title=ep+' RPP paired shifts');fig.savefig(F/('RPP_shifts_'+ep+'.png'));plt.close(fig)
    deltas.append(dict(contrast='RPP_rest_rMBF_before_after',**delta(df.loc[elig,'RPP_rest'],df.loc[elig,'rMBF_TOT_IQ'],df.loc[elig,'rMBF_NAC_RPP'])))
    save(rpp,'11_RPP_associations');save(groups,'12_RPP_groups');save(changes,'13_RPP_changes');save(deltas,'14_RPP_delta')
    bmi=[]
    for e in ['sMBF','rMBF','MFR']:
        for t in ['TOT','LAD','LCX','RCA']:
            x=df[e+'_'+t+'_IQ'];y=df[e+'_'+t+'_IQ_AC']
            absolute=abs(y-x);percent=100*absolute/x
            family='BMI_global' if t=='TOT' else 'BMI_territory_'+e
            for scale,v in [('absolute',absolute),('percent',percent)]:
                bmi.append(dict(endpoint=e,territory=t,family=family,scale=scale,primary=(scale=='absolute'),status='planned' if t=='TOT' or e=='sMBF' else 'additional exploratory',**corr(df.BMI,v)))
    bmi=pd.DataFrame(bmi);bmi['p_holm']=np.nan
    for (family,scale),idx in bmi.groupby(['family','scale']).groups.items():bmi.loc[idx,'p_holm']=holm(bmi.loc[idx,'p'])
    save(bmi,'15_BMI_AC');om=[];post=[]
    for e in ['sMBF','rMBF','MFR']:
        for scale in ['absolute','percent']:
            w={}
            for t in ['LAD','LCX','RCA']:
                x=df[e+'_'+t+'_IQ'];v=abs(df[e+'_'+t+'_IQ_AC']-x);w[t]=v if scale=='absolute' else 100*v/x
            wide=pd.DataFrame(w).dropna();test=stats.friedmanchisquare(*[wide[t] for t in w]);rec=dict(endpoint=e,scale=scale,n=len(wide),p=test.pvalue,statistic=test.statistic)
            for t in w:rec.update(summaries(wide[t],t+'_'))
            om.append(rec)
            if np.isfinite(test.pvalue) and test.pvalue<.05:
                local=[]
                for a,b in itertools.combinations(w,2):
                    d=wide[a]-wide[b];local.append(dict(endpoint=e,scale=scale,pair=a+'-'+b,p=stats.wilcoxon(d).pvalue if np.any(d) else 1.))
                adj=holm([x['p'] for x in local])
                for r,h in zip(local,adj):r['p_holm']=h
                post+=local
    save(om,'16_territory_omnibus');save(post,'17_territory_gated_posthoc')
    fam={'sMBF':[('NAC','sMBF_TOT_IQ'),('AC','sMBF_TOT_IQ_AC')],'MFR':[('NAC','MFR_TOT_IQ'),('NAC_RPP','MFR_NAC_RPP'),('AC','MFR_TOT_IQ_AC'),('AC_RPP','MFR_AC_RPP')]}
    records=[]
    for population,mask in [('broad_RPP_available',rpp_available),('correctly_timed_RPP',elig)]:
        for family,variants in fam.items():
            for label,c in variants:records.append(dict(population=population,family=family,variant=label,**corr(df.loc[mask,'CT_BCIS_JS'],df.loc[mask,c])))
    corrs=pd.DataFrame.from_records(records);corrs['p_holm_within_family']=np.nan
    for (population,family),idx in corrs.groupby(['population','family']).groups.items():corrs.loc[idx,'p_holm_within_family']=holm(corrs.loc[idx,'p'])
    save(corrs,'18_BCIS_correlations')
    contrasts=[('stress_AC','sMBF_TOT_IQ','sMBF_TOT_IQ_AC'),('MFR_RPP_NAC','MFR_NAC_baseline','MFR_NAC_RPP'),('MFR_AC','MFR_TOT_IQ','MFR_TOT_IQ_AC'),('MFR_RPP_AC','MFR_AC_baseline','MFR_AC_RPP'),('MFR_AC_with_RPP','MFR_NAC_RPP','MFR_AC_RPP'),('combined','MFR_NAC_baseline','MFR_AC_RPP')]
    dd=pd.DataFrame([dict(contrast=l,**delta(df.loc[rpp_available,'CT_BCIS_JS'],df.loc[rpp_available,a],df.loc[rpp_available,b])) for l,a,b in contrasts]);dd['p_approx_holm']=holm(dd.p_approx);save(dd,'19_BCIS_contrasts')
    for population,mask in [('broad_RPP_available',rpp_available),('correctly_timed_RPP',elig)]:
        for family,variants in fam.items():
            for label,c in variants:
                tmp=df.loc[mask].copy();tmp['CT_per2']=tmp.CT_BCIS_JS/2
                rr,ii=model(tmp,c,['CT_per2','Age','Sex(1=M)'],family+'_'+label+'_'+population);reg+=rr;infl+=ii
    save(reg,'20_regressions_HC3');save(infl,'21_influence')
    # CT missingness comparisons are descriptive even with only one CT-missing patient; do not silently omit.
    miss=df.CT_BCIS_JS.isna();save([dict(variable=c,**summaries(df.loc[~miss,c],'CT_available_'),**summaries(df.loc[miss,c],'CT_missing_'),note='Descriptive only; no test with tiny missing group') for c in ['Age','BMI','sMBF_TOT_IQ','rMBF_TOT_IQ','MFR_TOT_IQ']],'22_CT_missingness_comparison')
    save([dict(family=f,tests=n,method=m,status=status) for f,n,m,status in [('BMI_global_absolute',3,'Holm','primary; absolute mL/g/min or unitless'),('BMI_global_percent',3,'Holm','sensitivity; absolute percent'),('BMI_territory_sMBF_absolute',3,'Holm','planned secondary; absolute mL/g/min'),('BMI_territory_sMBF_percent',3,'Holm','sensitivity; absolute percent'),('BMI_territory_rMBF_absolute',3,'Holm','additional exploratory; absolute mL/g/min'),('BMI_territory_rMBF_percent',3,'Holm','sensitivity; absolute percent'),('BMI_territory_MFR_absolute',3,'Holm','additional exploratory; absolute unitless'),('BMI_territory_MFR_percent',3,'Holm','sensitivity; absolute percent'),('CT_sMBF_broad_RPP_available',2,'Holm','primary anatomical corroboration'),('CT_sMBF_correctly_timed_RPP',2,'Holm','sensitivity; restricted RPP cohort'),('CT_MFR_broad_RPP_available',4,'Holm','primary anatomical corroboration'),('CT_MFR_correctly_timed_RPP',4,'Holm','sensitivity; restricted RPP cohort'),('CT_contrasts',6,'Holm on approximate p-values','exploratory; requires methodological review'),('Territory',6,'Six nominal omnibus screens; within-screen 3-pair Holm after p<.05','exploratory; no across-screen FWER guarantee'),('RPP and regression','multiple','Nominal supportive inference','exploratory; not additional confirmatory claims')]],'23_multiplicity')
    report=['# MY-FUSION execution report','This is an executed research workflow, not independent statistical sign-off.', 'Source hash: '+hashlib.sha256(source.read_bytes()).hexdigest(), 'Resamples per bootstrap/permutation: '+str(B),'Validation: '+str(observed),'Important: 57 eligibility and two technical exclusions are user-supplied, not independently established from 55-row file. Missingness reasons need a source audit.','RPP physiological analyses use the immediate pre-rest correctly timed cohort only. Anatomical CT-BCIS-JS corroboration uses the broader cohort with any available positive resting RPP as primary, with the correctly timed cohort as sensitivity; non-contemporaneous RPP values introduce normalization uncertainty and are acknowledged.','BMI-AC associations use absolute AC-minus-NAC differences in native physical units as primary; absolute percentage differences are retained as sensitivity. RPP-rMBF regressions report HC3 robust inference as conservative primary and conventional OLS as complementary; Spearman remains primary.','Delta-rho uses approximate centered bootstrap, not an assumed-valid within-patient label swap. Equality of correlations does not imply label exchangeability.','Nonpositive flows are flagged and excluded; source values retained. No discretionary extreme-value exclusion or alternative RPP threshold sensitivity is added without clinical specification.','Historical files/raw transcript are not part of this rebuild.','## Tables']
    for f in sorted(T.glob('*.csv')):
        report.append('### '+f.name)
        try:report.append(pd.read_csv(f).to_csv(index=False))
        except pd.errors.EmptyDataError:report.append('No rows; not applicable / no gate passed.')
    (OUT/'REPORT.md').write_text('\n\n'.join(report),encoding='utf-8')
    # consolidated workbook
    with pd.ExcelWriter(OUT/'all_tables.xlsx',engine='openpyxl') as writer:
        for f in sorted(T.glob('*.csv')):
            try:pd.read_csv(f).to_excel(writer,sheet_name=f.stem[:31],index=False)
            except pd.errors.EmptyDataError:pd.DataFrame({'status':['No applicable rows']}).to_excel(writer,sheet_name=f.stem[:31],index=False)
    json.dump(dict(status='complete',seed=20261103,resamples=B,python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),open(OUT/'logs'/'metadata.json','w'),indent=2)
    print('ANALYSIS COMPLETE',flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        logging.exception('Analysis failed');raise
