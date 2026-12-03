import sys
import csv
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script import script_multiseed as sm

class InputDropGCN(sm.FastGCN):
    def __init__(self,adj_scipy,*args,input_dropout=.5,**kwargs):
        super().__init__(adj_scipy,*args,**kwargs)
        self.input_dropout=input_dropout
        self.full_ax=None
        self.input_x=None

    def to_csr(self,mx):
        mx=mx.tocsr().astype(np.float32)
        return torch.sparse_csr_tensor(torch.from_numpy(mx.indptr.astype(np.int64)),torch.from_numpy(mx.indices.astype(np.int64)),torch.from_numpy(mx.data.copy()),size=mx.shape)

    def forward(self,X,A,embedding=False):
        if self.input_x is None:
            self.input_x=sp.csr_matrix(X.detach().numpy())
        if self.full_ax is None:
            self.full_ax=self.to_csr(self.adj_scipy@self.input_x)
        if self.training and self.input_dropout>0:
            x=self.input_x.copy()
            p=self.input_dropout
            x.data*=((np.random.random(x.nnz)>=p).astype(np.float32)/(1-p))
            self.cached_first=self.to_csr(self.adj_scipy@x)
        else:
            self.cached_first=self.full_ax
        self.cached_is_dense=False
        return super().forward(X,A,embedding)

def fit_input(name,g,adj,seed,cfg,outdir=None):
    prior=sm.FastGCN
    sm.FastGCN=lambda adj_scipy,*args,**kwargs:InputDropGCN(adj_scipy,*args,input_dropout=cfg['input_dropout'],**kwargs)
    try:
        return sm.fit_one(name,g,adj,seed,cfg,outdir)
    finally:
        sm.FastGCN=prior

def main():
    torch.set_num_threads(1)
    g,adj=sm.load_graph('citeseer')
    out=ROOT/'result'/'stage_5_result'/'citeseer_tuning'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,p,d,wd,width in [('inputdrop30',.3,.5,.0005,32),('inputdrop50',.5,.5,.0005,32),('inputdrop30wd1',.3,.5,.0001,32),('inputdrop50_64',.5,.5,.0005,64)]:
        cfg={'name':name,'hidden_dims':[width],'lr':.01,'dropout':d,'input_dropout':p,'weight_decay':wd,'epochs':200,'patience':40}
        for seed in (170,171,172):
            t=time.time()
            r=fit_input('citeseer',g,adj,seed,cfg)
            rows.append(r)
            print(name,seed,'val_acc',round(r['best_val_accuracy'],4),'val_loss',round(r['best_val_loss'],4),'sec',round(time.time()-t,1),flush=True)
            with (out/'inputdrop_runs.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
    for name in dict.fromkeys(r['config'] for r in rows):
        r=[a for a in rows if a['config']==name]
        print('SUMMARY',name,'validation accuracy',np.mean([a['best_val_accuracy'] for a in r]),'validation loss',np.mean([a['best_val_loss'] for a in r]),flush=True)

if __name__=='__main__':main()
