# R2.3: koreksi perbandingan ganda untuk p-value permutasi Tabel 4
import pandas as pd
from statsmodels.stats.multitest import multipletests
T=pd.read_csv('tabel_RQ1_ICC.csv')
T['p_SD_BH']=multipletests(T.p_SD_perm,method='fdr_bh')[1]
T['p_ICC_BH']=multipletests(T.p_ICC_perm,method='fdr_bh')[1]
T['p_ICC_Holm']=multipletests(T.p_ICC_perm,method='holm')[1]
out=T[['rating','p_SD_perm','p_SD_BH','p_ICC_perm','p_ICC_BH','p_ICC_Holm']]
out.to_csv('tabel_RQ1_p_terkoreksi.csv',index=False)
print(out.round(3).to_string(index=False))
