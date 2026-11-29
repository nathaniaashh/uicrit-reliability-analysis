# R3.1: tabel rekonsiliasi jumlah komentar / baris / layar per analisis
import pandas as pd
A=pd.read_pickle('A_all_comments.pkl'); d=pd.read_pickle('parsed.pkl')
cnt=d.groupby('rico_id').size(); three=set(cnt[cnt==3].index)
rows=[]
def add(nama,sub):
    s3=sub[sub.rico_id.isin(three)]
    rows.append(dict(himpunan=nama,komentar_semua_layar=len(sub),baris_semua_layar=sub.row.nunique(),layar_semua=sub.rico_id.nunique(),
                     komentar_layar3=len(s3),baris_layar3=s3.row.nunique(),layar3=s3.rico_id.nunique()))
add('human',A[A.src=='human'])
add('human tanpa awalan LLM',A[(A.src=='human')&(~A.llm_prefix)])
add('human+both',A[A.src.isin(['human','both'])])
add('semua komentar',A)
T=pd.DataFrame(rows); T.to_csv('tabel_rekonsiliasi_jumlah.csv',index=False); print(T.to_string(index=False))
print('layar total:',d.rico_id.nunique(),'| layar dengan 3 penilai:',len(three),'| baris total:',len(d))
