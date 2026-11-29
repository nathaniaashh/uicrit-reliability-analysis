# R1.2: ulangi regresi utama k=5 dengan setiap topik bergantian sebagai acuan
import pandas as pd, numpy as np, statsmodels.formula.api as smf
R=pd.read_pickle('R_rater.pkl'); K=5
RT={'aesthetics_rating':'Aesthetics','usability_rating':'Usability','design_quality_rating':'Design quality'}
for c in ['n_c','mean_len']: R['z_'+c]=(R[c]-R[c].mean())/R[c].std()
om=[]; co=[]
for ref in range(K):
    TOP=[f't{i}' for i in range(K) if i!=ref]
    for r,lab in RT.items():
        R['z_oth']=(R['oth_'+r]-R['oth_'+r].mean())/R['oth_'+r].std()
        for resp,rl in [('abs_'+r,'mutlak'),('dev_'+r,'bertanda')]:
            m=smf.ols(f'{resp} ~ '+'+'.join(TOP+['z_oth','z_n_c','z_mean_len']),R).fit(cov_type='cluster',cov_kwds={'groups':R.rico_id.values})
            w=m.wald_test(', '.join(f'{t}=0' for t in TOP),use_f=False,scalar=True)
            om.append(dict(acuan=f't{ref}',rating=lab,respons=rl,Wald_chi2=float(w.statistic),p=float(w.pvalue)))
            ci=m.conf_int()
            for t in TOP: co.append(dict(acuan=f't{ref}',rating=lab,respons=rl,topik=t,beta=m.params[t],ci_lo=ci.loc[t,0],ci_hi=ci.loc[t,1],p=m.pvalues[t]))
O=pd.DataFrame(om); C=pd.DataFrame(co)
O.to_csv('tabel_A4b_omnibus_acuan_berbeda.csv',index=False); C.to_csv('tabel_A4b_koefisien_acuan_berbeda.csv',index=False)
print('Wald chi2 omnibus per acuan (harus sama):'); print(O.pivot_table(index=['rating','respons'],columns='acuan',values='Wald_chi2').round(4).to_string())
