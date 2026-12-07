import copy
import numpy as np
import torch
from torch import nn
from local_code.base_class.method import method


class Method_GCN(method,nn.Module):
    def __init__(self,mName='GCN',mDescription='',input_dim=1433,num_classes=7,hidden_dims=(16,),learning_rate=0.01,max_epoch=160,patience=25,dropout=0.5,weight_decay=0.0005):
        method.__init__(self,mName,mDescription)
        nn.Module.__init__(self)
        dims=[input_dim,*hidden_dims,num_classes]
        self.layers=nn.ModuleList([nn.Linear(dims[i],dims[i+1]) for i in range(len(dims)-1)])
        self.learning_rate=learning_rate
        self.max_epoch=max_epoch
        self.patience=patience
        self.dropout=dropout
        self.weight_decay=weight_decay
        self.history=[]
        self.best_epoch=0
        self.best_val_loss=None

    def forward(self,X,A,embedding=False):
        h=X
        emb=None
        for i,layer in enumerate(self.layers):
            h=nn.functional.dropout(h,p=self.dropout,training=self.training)
            h=layer(torch.sparse.mm(A,h))
            if i<len(self.layers)-1:
                h=torch.relu(h)
                emb=h
        return emb if embedding else h

    def run(self):
        graph=self.data['graph']
        idx=self.data['train_test_val']
        X=graph['X']
        y=graph['y']
        A=graph['utility']['A']
        train=idx['idx_train']
        val=idx['idx_val']
        test=idx['idx_test']
        optimizer=torch.optim.Adam(self.parameters(),lr=self.learning_rate,weight_decay=self.weight_decay)
        best_loss=float('inf')
        best_state=None
        wait=0
        for epoch in range(1,self.max_epoch+1):
            self.train()
            optimizer.zero_grad()
            outputs=self.forward(X,A)
            loss=nn.functional.cross_entropy(outputs[train],y[train])
            loss.backward()
            optimizer.step()
            self.eval()
            with torch.no_grad():
                pred=self.forward(X,A)
                tr_loss=nn.functional.cross_entropy(pred[train],y[train]).item()
                val_loss=nn.functional.cross_entropy(pred[val],y[val]).item()
                train_acc=(pred[train].argmax(dim=1)==y[train]).float().mean().item()
                val_acc=(pred[val].argmax(dim=1)==y[val]).float().mean().item()
            self.history.append({'epoch':epoch,'train_loss':tr_loss,'val_loss':val_loss,'train_accuracy':train_acc,'val_accuracy':val_acc})
            if val_loss<best_loss-1e-5:
                best_loss=val_loss
                self.best_epoch=epoch
                best_state=copy.deepcopy(self.state_dict())
                wait=0
            else:
                wait+=1
            if epoch==1 or epoch%10==0:
                print(f'Epoch {epoch:3} train_loss={tr_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}',flush=True)
            if wait>=self.patience:
                break
        self.best_val_loss=best_loss
        self.load_state_dict(best_state)
        self.eval()
        with torch.no_grad():
            logits=self.forward(X,A)
            pred=logits[test].argmax(dim=1).cpu().numpy()
            correct=y[test].cpu().numpy()
            emb=self.forward(X,A,embedding=True).cpu().numpy()
        return {'pred_y':pred,'true_y':correct,'embeddings':emb}
