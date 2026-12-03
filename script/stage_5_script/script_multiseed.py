import sys
import os
import json
import csv
import copy
import time
import math
import random
import argparse
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
import torch
import scipy.sparse as sp
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from local_code.stage_5_code.Dataset_Loader import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from sklearn.metrics import accuracy_score,precision_recall_fscore_support

class FastGCN(Method_GCN):
    def __init__(self,adj_scipy,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.adj_scipy=adj_scipy
        self.cached_first=None
        self.cached_is_dense=False

    def forward(self,X,A,embedding=False):
        h=X
        emb=None
        for i,layer in enumerate(self.layers):
            if i==0:
                if self.cached_first is None:
                    tmp=(self.adj_scipy@sp.csr_matrix(X.detach().numpy())).tocsr().astype(np.float32)
                    self.cached_is_dense=tmp.nnz/(tmp.shape[0]*tmp.shape[1])>0.25
                    if self.cached_is_dense:
                        self.cached_first=torch.from_numpy(tmp.toarray())
                    else:
                        self.cached_first=torch.sparse_csr_tensor(torch.from_numpy(tmp.indptr.astype(np.int64)),torch.from_numpy(tmp.indices.astype(np.int64)),torch.from_numpy(tmp.data.copy()),size=tmp.shape)
                if self.cached_is_dense:
                    h=F.linear(self.cached_first,layer.weight,layer.bias)
                else:
                    h=torch.sparse.mm(self.cached_first,layer.weight.T)+layer.bias
            else:
                h=F.dropout(h,p=self.dropout,training=self.training)
                h=layer(torch.sparse.mm(A,h))
            if i<len(self.layers)-1:
                h=torch.relu(h)
                emb=h
        return emb if embedding else h

def get_split(y,name,seed):
    rng=np.random.default_rng(seed)
    train=[]
    test=[]
    val=[]
    tn={'cora':150,'citeseer':200,'pubmed':200}[name]
    vn={'cora':10,'citeseer':20,'pubmed':100}[name]
    for c in sorted(np.unique(y)):
        a=np.flatnonzero(y==c)
        rng.shuffle(a)
        train.extend(a[:20])
        test.extend(a[20:20+tn])
        val.extend(a[20+tn:20+tn+vn])
    rng.shuffle(train)
    rng.shuffle(test)
    rng.shuffle(val)
    return {k:torch.tensor(v,dtype=torch.long) for k,v in [('idx_train',train),('idx_val',val),('idx_test',test)]}

def load_graph(name):
    loader=Dataset_Loader(name,'',170)
    loader.dataset_source_folder_path=ROOT/'data'/'stage_5_data'/name
    loaded=loader.load()
    g=loaded['graph']
    A=g['utility']['A'].coalesce()
    adj=sp.csr_matrix((A.values().numpy(),(A.indices()[0].numpy(),A.indices()[1].numpy())),shape=A.shape)
    return g,adj

def fit_one(name,g,adj,seed,cfg,outdir=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    y=g['y']
    X=g['X']
    A=g['utility']['A']
    split=get_split(y.numpy(),name,seed)
    num_class=int(y.max().item()+1)
    model=FastGCN(adj,'GCN','',X.shape[1],num_class,tuple(cfg['hidden_dims']),cfg['lr'],cfg['epochs'],cfg['patience'],cfg['dropout'],cfg['weight_decay'])
    model.data={'graph':g,'train_test_val':split}
    with open(os.devnull,'w') as sink, redirect_stdout(sink):
        result=model.run()
    truth=result['true_y']
    pred=result['pred_y']
    p,r,f,_=precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)
    row={'dataset':name,'seed':seed,'config':cfg['name'],'hidden_dims':'-'.join(map(str,cfg['hidden_dims'])),'learning_rate':cfg['lr'],'dropout':cfg['dropout'],'weight_decay':cfg['weight_decay'],'epochs_run':len(model.history),'best_epoch':model.best_epoch,'best_val_loss':model.best_val_loss,'best_val_accuracy':model.history[model.best_epoch-1]['val_accuracy'],'accuracy':accuracy_score(truth,pred),'precision_macro':p,'recall_macro':r,'f1_macro':f,'train_nodes':len(split['idx_train']),'test_nodes':len(split['idx_test']),'val_nodes':len(split['idx_val'])}
    if outdir:
        dst=Path(outdir)/name/cfg['name']/f'seed_{seed}'
        dst.mkdir(parents=True,exist_ok=True)
        torch.save(model.state_dict(),dst/'gcn_weights.pt')
        with (dst/'metrics.json').open('w') as w:json.dump(row,w,indent=2)
        with (dst/'split_indices.json').open('w') as w:json.dump({k:v.tolist() for k,v in split.items()},w)
        with (dst/'training_history.csv').open('w',newline='') as w:
            writer=csv.DictWriter(w,fieldnames=list(model.history[0]))
            writer.writeheader();writer.writerows(model.history)
    return row

CONFIGS={
    'baseline':{'name':'baseline','hidden_dims':[16],'lr':.01,'dropout':.5,'weight_decay':.0005,'epochs':180,'patience':30},
    'width32':{'name':'width32','hidden_dims':[32],'lr':.01,'dropout':.5,'weight_decay':.0005,'epochs':180,'patience':30},
    'dropout30':{'name':'dropout30','hidden_dims':[16],'lr':.01,'dropout':.3,'weight_decay':.0005,'epochs':180,'patience':30},
    'weight_decay10':{'name':'weight_decay10','hidden_dims':[16],'lr':.01,'dropout':.5,'weight_decay':.001,'epochs':180,'patience':30},
    'width32drop30':{'name':'width32drop30','hidden_dims':[32],'lr':.01,'dropout':.3,'weight_decay':.0005,'epochs':180,'patience':30},
}

def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=['cora','citeseer','pubmed'],default=['citeseer','pubmed'])
    p.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=['baseline','width32','dropout30'])
    p.add_argument('--seeds',nargs='+',type=int,default=[170])
    p.add_argument('--output',default=str(ROOT/'result'/'stage_5_result'/'multiseed'))
    p.add_argument('--save-models',action='store_true')
    p.add_argument('--epochs',type=int,default=180)
    a=p.parse_args()
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    f=out/'runs.csv'
    if f.exists():
        with f.open() as r:rows=list(csv.DictReader(r))
    done={(r['dataset'],r['config'],int(r['seed'])) for r in rows}
    for name in a.datasets:
        t=time.time()
        graph,adj=load_graph(name)
        print('LOADED',name,'nodes',len(graph['y']),'elapsed',round(time.time()-t,2),flush=True)
        for key in a.configs:
            cfg=copy.deepcopy(CONFIGS[key]);cfg['epochs']=a.epochs
            for seed in a.seeds:
                if (name,key,seed) in done:continue
                t=time.time()
                row=fit_one(name,graph,adj,seed,cfg,out if a.save_models else None)
                rows.append(row)
                print('RUN',name,key,seed,'accuracy',f'{100*row["accuracy"]:.2f}%','val',f'{100*row["best_val_accuracy"]:.2f}%','best_epoch',row['best_epoch'],'seconds',round(time.time()-t,1),flush=True)
                with f.open('w',newline='') as w:
                    writer=csv.DictWriter(w,fieldnames=list(row))
                    writer.writeheader();writer.writerows(rows)

if __name__=='__main__':main()
