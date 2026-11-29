# R2.2: reliabilitas per kelompok anotasi (baris berawalan "LLM Comment" vs dua baris lain)
import pandas as pd, numpy as np
from scipy import stats
d=pd.read_pickle('parsed.pkl'); A=pd.read_pickle('A_all_comments.pkl')
cnt=d.groupby('rico_id').size(); three=cnt[cnt==3].index
d['pref']=d.index.map(A.groupby('row').llm_prefix.mean()).astype(float)   # definisi sama dgn a5_sens.py
d3=d[d.rico_id.isin(three)].copy()
cp=d3.groupby('rico_id').pref.apply(lambda x:int((x==1).sum())); keep=cp[cp==1].index
w=d3[d3.rico_id.isin(keep)]
RT={'aesthetics_rating':'Aesthetics','usability_rating':'Usability','design_quality_rating':'Design quality'}
def icc1(M):
    n,k=M.shape; gm=M.mean(); rm=M.mean(1)
    msb=k*((rm-gm)**2).sum()/(n-1); msw=((M-rm[:,None])**2).sum()/(n*(k-1))
    return (msb-msw)/(msb+(k-1)*msw)
def ci(M,f,B=2000,seed=42):
    rng=np.random.default_rng(seed); n=len(M)
    v=[f(M[rng.integers(0,n,n)]) for _ in range(B)]; return np.percentile(v,[2.5,97.5])
def zcols(M):   # samakan rata-rata dan SD tiap kolom: buang beda rata-rata DAN beda sebaran antar-kelompok
    Z=M.copy(); Z[:,0]=(M[:,0]-M[:,0].mean())/M[:,0].std(ddof=1); Z[:,1:]=(M[:,1:]-M[:,1:].mean())/M[:,1:].std(ddof=1); return Z
rows=[]
for r,lab in RT.items():
    P=w[w.pref==1].set_index('rico_id')[r]; Q=w[w.pref!=1].groupby('rico_id')[r].apply(list)
    ok=[i for i in keep if i in P.index and len(Q[i])==2]
    M=np.array([[P[i]]+Q[i] for i in ok],float); N=M[:,1:]; Z=zcols(M)
    l2=ci(N,icc1); lz=ci(Z,icc1)
    rows.append(dict(rating=lab,n_layar=len(M),
        rata_prefix=M[:,0].mean(),rata_lain=N.mean(),SD_prefix=M[:,0].std(ddof=1),SD_lain=N.std(ddof=1),
        Levene_p=stats.levene(M[:,0],N.ravel())[1],
        ICC_2rater_tanpa_prefix=icc1(N),lo_2=l2[0],hi_2=l2[1],
        ICC_3rater_mentah=icc1(M),ICC_3rater_distandarkan=icc1(Z),lo_z=lz[0],hi_z=lz[1]))
T=pd.DataFrame(rows); T.to_csv('tabel_A5b_ICC_per_kelompok.csv',index=False)
print('layar dengan tepat 1 baris berawalan:',len(keep),'dari',len(three)); print(T.round(3).T.to_string())
