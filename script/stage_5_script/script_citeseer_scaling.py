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
    ('scale3_wd5',3,.0005,32),
    ('scale10_wd5',10,.0005,32),
    ('scale30_wd5',30,.0005,32),
    ('scale3_wd1',3,.0001,32),
    ('scale10_wd1',10,.0001,32),
    ('scale30_wd1',30,.0001,32),
    ('scale10_wd0',10,0,32),
    ('scale1_wd0',1,0,32),
    ('scale10_wd1h64',10,.0001,64),
]
torch.set_num_threads(1)
g,adj=load_graph('citeseer')
X=g['X']
rows=[]
for name,scale,wd,hidden in variants:
    g['X']=X*scale
    for seed in (170,171,172):
        cfg={'name':name,'hidden_dims':[hidden],'lr':.01,'dropout':.5,'weight_decay':wd,'epochs':250,'patience':40}
        t=time.time()
        r=fit_one('citeseer',g,adj,seed,cfg)
        rows.append(r)
        print(name,seed,'val_acc',round(r['best_val_accuracy'],4),'val_loss',round(r['best_val_loss'],4),'epoch',r['best_epoch'],'sec',round(time.time()-t,1),flush=True)
        with (OUT/'scale_runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
for name,*_ in variants:
    part=[r for r in rows if r['config']==name]
    print('SUMMARY',name,'avg_val_acc',round(np.mean([a['best_val_accuracy'] for a in part]),4),'avg_val_loss',round(np.mean([a['best_val_loss'] for a in part]),4),flush=True)
