import sys
import csv
import json
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script.script_multiseed import FastGCN,get_split,load_graph

def main():
    torch.set_num_threads(1)
    g,adj=load_graph('citeseer')
    X,y,A=g['X'],g['y'],g['utility']['A']
    dst=ROOT/'result'/'stage_5_result'/'citeseer_ensemble'
    dst.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(170,180):
        split=get_split(y.numpy(),'citeseer',seed)
        test=split['idx_test']
        prob=[]
        for i in range(3):
            init_seed=seed+i*10000
            random.seed(init_seed)
            np.random.seed(init_seed)
            torch.manual_seed(init_seed)
            model=FastGCN(adj,'GCN','',X.shape[1],int(y.max())+1,(32,),.01,160,30,.5,.0005)
            model.data={'graph':g,'train_test_val':split}
            model.run()
            model.eval()
            with torch.no_grad():
                p=F.softmax(model.forward(X,A)[test],dim=1).cpu().numpy()
            prob.append(p)
            folder=dst/f'seed_{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),folder/f'model_{i}.pt')
            with (folder/f'model_{i}_history.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(model.history[0]));w.writeheader();w.writerows(model.history)
        pred=np.mean(prob,axis=0).argmax(axis=1)
        true=y[test].numpy()
        p,r,f,_=precision_recall_fscore_support(true,pred,average='macro',zero_division=0)
        row={'dataset':'citeseer','seed':seed,'models':3,'accuracy':accuracy_score(true,pred),'precision_macro':p,'recall_macro':r,'f1_macro':f,'train_nodes':len(split['idx_train']),'val_nodes':len(split['idx_val']),'test_nodes':len(test)}
        rows.append(row)
        with (folder/'split_indices.json').open('w') as fp:json.dump({k:v.tolist() for k,v in split.items()},fp)
        np.savez_compressed(folder/'predictions.npz',y_true=true,y_pred=pred,ensemble_prob=np.mean(prob,axis=0))
        print('SPLIT',seed,'ensemble_accuracy',round(row['accuracy']*100,2),'macro_f1',round(row['f1_macro']*100,2),flush=True)
        with (dst/'runs.csv').open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(row));writer.writeheader();writer.writerows(rows)
    accuracy=np.array([r['accuracy']*100 for r in rows])
    mf1=np.array([r['f1_macro']*100 for r in rows])
    summary={'dataset':'citeseer','ensemble_size':3,'n_splits':len(rows),'mean_accuracy_percent':float(np.mean(accuracy)),'sem_accuracy_percent':float(np.std(accuracy,ddof=1)/np.sqrt(len(rows))),'std_accuracy_percent':float(np.std(accuracy,ddof=1)),'mean_macro_f1_percent':float(np.mean(mf1)),'base_model':'2-layer GCN, hidden_dim=32, Adam lr=0.01, weight_decay=0.0005, dropout=0.5, epochs=160, patience=30','seeds':list(range(170,180))}
    with (dst/'summary.json').open('w') as f:json.dump(summary,f,indent=2)
    print('SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':main()
