import sys
import csv
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script.script_multiseed import load_graph,fit_one

OUT=ROOT/'result'/'stage_5_result'/'citeseer_tuning'
OUT.mkdir(parents=True,exist_ok=True)

variants=[
    ('width32',32,.5,.0005,.01,'row'),
    ('drop30',32,.3,.0005,.01,'row'),
    ('drop10',32,.1,.0005,.01,'row'),
    ('width64',64,.5,.0005,.01,'row'),
    ('width64drop30',64,.3,.0005,.01,'row'),
    ('wd0001',32,.5,.0001,.01,'row'),
    ('wd001',32,.5,.001,.01,'row'),
    ('lr005',32,.5,.0005,.005,'row'),
    ('raw32',32,.5,.0005,.01,'raw'),
    ('raw64',64,.5,.0005,.01,'raw'),
]

torch.set_num_threads(1)
g,adj=load_graph('citeseer')
X=g['X']
rows=[]
for name,h,drop,wd,lr,norm in variants:
    g['X']=X if norm=='row' else (X>0).float()
    for seed in (170,171,172):
        cfg={'name':name,'hidden_dims':[h],'lr':lr,'dropout':drop,'weight_decay':wd,'epochs':200,'patience':40}
        t=time.time()
        r=fit_one('citeseer',g,adj,seed,cfg)
        rows.append(r)
        print(name,seed,'validation_acc',round(r['best_val_accuracy'],4),'validation_loss',round(r['best_val_loss'],4),'epoch',r['best_epoch'],'seconds',round(time.time()-t,1),flush=True)
        with (OUT/'screen_runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r))
            w.writeheader()
            w.writerows(rows)
g['X']=X
print('SCREENS DONE')
for name,*_ in variants:
    subset=[r for r in rows if r['config']==name]
    print('SUMMARY',name,'mean_val_acc',round(np.mean([r['best_val_accuracy'] for r in subset]),4),'mean_val_loss',round(np.mean([r['best_val_loss'] for r in subset]),4),flush=True)
