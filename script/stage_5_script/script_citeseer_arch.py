import sys
import csv
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script import script_multiseed as sm

class ArchGCN(sm.FastGCN):
    def __init__(self,adj_scipy,*args,norm_type='none',skip=False,**kwargs):
        super().__init__(adj_scipy,*args,**kwargs)
        hidden=self.layers[0].out_features
        self.norm_type=norm_type
        self.norm=nn.BatchNorm1d(hidden) if norm_type=='batch' else nn.LayerNorm(hidden) if norm_type=='layer' else nn.Identity()
        self.skip=nn.Linear(self.layers[0].in_features,self.layers[-1].out_features) if skip else None

    def forward(self,X,A,embedding=False):
        if self.cached_first is None:
            ax=(self.adj_scipy@sp.csr_matrix(X.detach().numpy())).tocsr().astype(np.float32)
            self.cached_is_dense=ax.nnz/(ax.shape[0]*ax.shape[1])>.25
            if self.cached_is_dense:
                self.cached_first=torch.from_numpy(ax.toarray())
            else:
                self.cached_first=torch.sparse_csr_tensor(torch.from_numpy(ax.indptr.astype(np.int64)),torch.from_numpy(ax.indices.astype(np.int64)),torch.from_numpy(ax.data.copy()),size=ax.shape)
        a=self.cached_first
        h=F.linear(a,self.layers[0].weight,self.layers[0].bias) if self.cached_is_dense else torch.sparse.mm(a,self.layers[0].weight.T)+self.layers[0].bias
        h=F.relu(self.norm(h))
        emb=h
        if embedding:
            return emb
        h=F.dropout(h,p=self.dropout,training=self.training)
        out=self.layers[1](torch.sparse.mm(A,h))
        if self.skip is not None:
            out=out+(F.linear(a,self.skip.weight,self.skip.bias) if self.cached_is_dense else torch.sparse.mm(a,self.skip.weight.T)+self.skip.bias)
        return out

def fit_arch(g,adj,seed,cfg,outdir=None):
    prior=sm.FastGCN
    sm.FastGCN=lambda adj_scipy,*args,**kwargs:ArchGCN(adj_scipy,*args,norm_type=cfg['norm_type'],skip=cfg['skip'],**kwargs)
    try:
        return sm.fit_one('citeseer',g,adj,seed,cfg,outdir)
    finally:
        sm.FastGCN=prior

def main():
    torch.set_num_threads(1)
    g,adj=sm.load_graph('citeseer')
    variants=[('batch32','batch',False,32),('layer32','layer',False,32),('batch64','batch',False,64),('layer64','layer',False,64),('skip32','none',True,32),('skip64','none',True,64)]
    out=ROOT/'result'/'stage_5_result'/'citeseer_tuning';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,norm,skip,h in variants:
        cfg={'name':name,'norm_type':norm,'skip':skip,'hidden_dims':[h],'lr':.01,'dropout':.5,'weight_decay':.0005,'epochs':250,'patience':40}
        for seed in (170,171,172):
            t=time.time();r=fit_arch(g,adj,seed,cfg)
            rows.append(r)
            print(name,seed,'val_acc',round(r['best_val_accuracy'],4),'val_loss',round(r['best_val_loss'],4),'epoch',r['best_epoch'],'sec',round(time.time()-t,1),flush=True)
            with (out/'arch_runs.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
    for name,*_ in variants:
        part=[r for r in rows if r['config']==name]
        print('SUMMARY',name,'val_acc',round(np.mean([r['best_val_accuracy'] for r in part]),4),'val_loss',round(np.mean([r['best_val_loss'] for r in part]),4),flush=True)

if __name__=='__main__':main()
