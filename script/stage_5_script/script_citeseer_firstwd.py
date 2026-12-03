import sys
import csv
import copy
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from script.stage_5_script import script_multiseed as sm

class FirstLayerWDGCN(sm.FastGCN):
    def run(self):
        g=self.data['graph']
        idx=self.data['train_test_val']
        X,y,A=g['X'],g['y'],g['utility']['A']
        train,val,test=idx['idx_train'],idx['idx_val'],idx['idx_test']
        first=[self.layers[0].weight]
        rest=[p for n,p in self.named_parameters() if n!='layers.0.weight']
        opt=torch.optim.Adam([{'params':first,'weight_decay':self.weight_decay},{'params':rest,'weight_decay':0}],lr=self.learning_rate)
        best_loss=float('inf')
        best_state=None
        wait=0
        for epoch in range(1,self.max_epoch+1):
            self.train()
            opt.zero_grad()
            logits=self.forward(X,A)
            loss=F.cross_entropy(logits[train],y[train])
            loss.backward()
            opt.step()
            self.eval()
            with torch.no_grad():
                logits=self.forward(X,A)
                tl=F.cross_entropy(logits[train],y[train]).item()
                vl=F.cross_entropy(logits[val],y[val]).item()
                ta=(logits[train].argmax(dim=1)==y[train]).float().mean().item()
                va=(logits[val].argmax(dim=1)==y[val]).float().mean().item()
            self.history.append({'epoch':epoch,'train_loss':tl,'val_loss':vl,'train_accuracy':ta,'val_accuracy':va})
            if vl<best_loss-1e-5:
                best_loss=vl
                best_state=copy.deepcopy(self.state_dict())
                self.best_epoch=epoch
                wait=0
            else:
                wait+=1
            if wait>=self.patience:
                break
        self.best_val_loss=best_loss
        self.load_state_dict(best_state)
        self.eval()
        with torch.no_grad():
            logits=self.forward(X,A)
            pred=logits[test].argmax(dim=1).numpy()
            truth=y[test].numpy()
            emb=self.forward(X,A,embedding=True).numpy()
        return {'pred_y':pred,'true_y':truth,'embeddings':emb}

def fit_first(g,adj,seed,cfg,outdir=None):
    before=sm.FastGCN
    sm.FastGCN=FirstLayerWDGCN
    try:
        return sm.fit_one('citeseer',g,adj,seed,cfg,outdir)
    finally:
        sm.FastGCN=before

def main():
    torch.set_num_threads(1)
    g,adj=sm.load_graph('citeseer')
    variants=[('firstwd5',32,.0005),('firstwd1',32,.0001),('firstwd10',32,.001),('firstwd5_h64',64,.0005)]
    out=ROOT/'result'/'stage_5_result'/'citeseer_tuning';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,h,wd in variants:
        cfg={'name':name,'hidden_dims':[h],'lr':.01,'dropout':.5,'weight_decay':wd,'epochs':250,'patience':40}
        for seed in (170,171,172):
            t=time.time();r=fit_first(g,adj,seed,cfg)
            rows.append(r)
            print(name,seed,'val_acc',round(r['best_val_accuracy'],4),'val_loss',round(r['best_val_loss'],4),'best',r['best_epoch'],'seconds',round(time.time()-t,1),flush=True)
            with (out/'firstwd_runs.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
    for name,*_ in variants:
        a=[r for r in rows if r['config']==name]
        print('SUMMARY',name,'val_acc',round(np.mean([r['best_val_accuracy'] for r in a]),4),'val_loss',round(np.mean([r['best_val_loss'] for r in a]),4),flush=True)

if __name__=='__main__':main()
