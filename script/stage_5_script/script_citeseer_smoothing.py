import sys
import csv
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script.script_multiseed import FastGCN,load_graph,get_split

def main():
    torch.set_num_threads(1)
    g,adj=load_graph('citeseer')
    X,y,A=g['X'],g['y'],g['utility']['A']
    n=int(y.max())+1
    R=sp.diags(1/np.maximum(1e-9,np.asarray(adj.sum(axis=1)).reshape(-1)))@adj
    root=ROOT/'result'/'stage_5_result'/'citeseer_ensemble'
    cache={}
    for seed in range(170,180):
        folder=root/f'seed_{seed}'
        split=get_split(y.numpy(),'citeseer',seed)
        probs=[]
        for i in range(3):
            model=FastGCN(adj,'GCN','',X.shape[1],n,(32,),.01,160,30,.5,.0005)
            model.load_state_dict(torch.load(folder/f'model_{i}.pt',map_location='cpu',weights_only=True))
            model.eval()
            with torch.no_grad():
                p=F.softmax(model.forward(X,A),dim=1).numpy()
            probs.append(p)
        base=np.mean(probs,axis=0)
        cache[seed]=(base,split)
    variants=[(steps,a) for steps in (1,2,3) for a in (0,.25,.5,.75,1.)]
    vals=[]
    for steps,alpha in variants:
        va=[]
        for seed in (170,171,172):
            base,split=cache[seed]
            curr=base.copy()
            train=split['idx_train'].numpy()
            for _ in range(steps):
                curr[train]=np.eye(n,dtype=np.float32)[y[train].numpy()]
                curr=R@curr
            p=(1-alpha)*base+alpha*curr
            v=split['idx_val'].numpy()
            va.append(accuracy_score(y[v].numpy(),p[v].argmax(axis=1)))
        vals.append({'steps':steps,'alpha':alpha,'mean_validation_accuracy':float(np.mean(va))})
    vals.sort(key=lambda a:(-a['mean_validation_accuracy'],a['steps'],a['alpha']))
    best=vals[0]
    print('SELECTED USING VALIDATION ONLY',best,flush=True)
    print('TOP',vals[:5],flush=True)
    rows=[]
    for seed in range(170,180):
        base,split=cache[seed]
        curr=base.copy()
        train=split['idx_train'].numpy()
        for _ in range(best['steps']):
            curr[train]=np.eye(n,dtype=np.float32)[y[train].numpy()]
            curr=R@curr
        p=(1-best['alpha'])*base+best['alpha']*curr
        test=split['idx_test'].numpy()
        true=y[test].numpy()
        pred=p[test].argmax(axis=1)
        pr,re,f1,_=precision_recall_fscore_support(true,pred,average='macro',zero_division=0)
        row={'seed':seed,'accuracy':accuracy_score(true,pred),'precision_macro':pr,'recall_macro':re,'f1_macro':f1}
        rows.append(row)
        print('SEED',seed,'smoothed_accuracy',round(row['accuracy']*100,2),flush=True)
    out=ROOT/'result'/'stage_5_result'/'citeseer_smoothing';out.mkdir(parents=True,exist_ok=True)
    with (out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    acc=np.array([r['accuracy']*100 for r in rows]);f1=np.array([r['f1_macro']*100 for r in rows])
    summary={'dataset':'citeseer','variant':'GCN ensemble with training-label-guided graph smoothing','best_validation_setup':best,'mean_accuracy_percent':float(acc.mean()),'sem_accuracy_percent':float(acc.std(ddof=1)/np.sqrt(len(acc))),'mean_macro_f1_percent':float(f1.mean()),'n_splits':len(rows)}
    with (out/'summary.json').open('w') as f:json.dump(summary,f,indent=2)
    with (out/'validation_grid.json').open('w') as f:json.dump(vals,f,indent=2)
    print('FINAL',json.dumps(summary),flush=True)

if __name__=='__main__':main()
