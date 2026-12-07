import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script.script_multiseed import load_graph,fit_one

def main():
    torch.set_num_threads(1)
    graph,adj=load_graph('citeseer')
    graph['X']=graph['X']*3.0
    cfg={'name':'feature_scale3','hidden_dims':[32],'lr':.01,'dropout':.5,'weight_decay':.0005,'epochs':250,'patience':40}
    out=ROOT/'result'/'stage_5_result'/'citeseer_optimized'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(170,180):
        r=fit_one('citeseer',graph,adj,seed,cfg,out)
        rows.append(r)
        print('Citeseer seed',seed,'accuracy',f'{100*r["accuracy"]:.2f}%','macro_f1',f'{100*r["f1_macro"]:.2f}%','best_epoch',r['best_epoch'],flush=True)
        with (out/'runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r))
            w.writeheader()
            w.writerows(rows)
    acc=np.array([r['accuracy']*100 for r in rows])
    f1=np.array([r['f1_macro']*100 for r in rows])
    summary={'dataset':'citeseer','config':'feature_scale3','n_seeds':len(rows),'mean_accuracy_percent':float(acc.mean()),'std_accuracy_percent':float(acc.std(ddof=1)),'sem_accuracy_percent':float(acc.std(ddof=1)/np.sqrt(len(acc))),'mean_macro_f1_percent':float(f1.mean()),'feature_scaling':3.0,'hidden_dims':[32],'dropout':.5,'learning_rate':.01,'weight_decay':.0005,'max_epochs':250,'patience':40,'seeds':list(range(170,180))}
    with (out/'summary.json').open('w') as f:json.dump(summary,f,indent=2)
    print('FINAL SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':main()
