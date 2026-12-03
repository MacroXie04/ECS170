import sys
import csv
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
import scipy.sparse as sp
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script.script_multiseed import load_graph,fit_one
OUT=ROOT/'result'/'stage_5_result'/'citeseer_tuning'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
g,adj=load_graph('citeseer')
X=g['X'];orig=sp.csr_matrix((X>0).numpy().astype(np.float32))
tfidf=TfidfTransformer(norm=None).fit_transform(orig)
variants=[
    ('tfidf_l1',normalize(tfidf,norm='l1'),32,.0005),
    ('tfidf_l2',normalize(tfidf,norm='l2'),32,.0005),
    ('binary_l2',normalize(orig,norm='l2'),32,.0005),
    ('tfidf_l2_wd1',normalize(tfidf,norm='l2'),32,.0001),
    ('tfidf_l2_h64',normalize(tfidf,norm='l2'),64,.0005),
    ('tfidf_l2_s3',normalize(tfidf,norm='l2')*3,32,.0005),
]
rows=[]
for name,features,hidden,wd in variants:
    g['X']=torch.from_numpy(features.toarray()).float()
    for seed in (170,171,172):
        cfg={'name':name,'hidden_dims':[hidden],'lr':.01,'dropout':.5,'weight_decay':wd,'epochs':250,'patience':40}
        t=time.time()
        r=fit_one('citeseer',g,adj,seed,cfg)
        rows.append(r)
        print(name,seed,'val_acc',round(r['best_val_accuracy'],4),'val_loss',round(r['best_val_loss'],4),'epoch',r['best_epoch'],'sec',round(time.time()-t,1),flush=True)
        with (OUT/'features_runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
for name,*_ in variants:
    a=[r for r in rows if r['config']==name]
    print('SUMMARY',name,'val_acc',round(np.mean([r['best_val_accuracy'] for r in a]),4),'val_loss',round(np.mean([r['best_val_loss'] for r in a]),4),flush=True)
