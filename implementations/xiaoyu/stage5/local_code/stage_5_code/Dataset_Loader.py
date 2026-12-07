from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from local_code.base_class.dataset import dataset


class Dataset_Loader(dataset):
    def __init__(self,dName='cora',dDescription='',seed=170):
        super().__init__(dName,dDescription)
        self.seed=seed
        self.dataset_source_folder_path=None

    def load(self):
        folder=Path(self.dataset_source_folder_path)
        if not (folder/'node').is_file() or not (folder/'link').is_file():
            raise FileNotFoundError(f'Missing node/link files: {folder}')
        ids=[]
        labels=[]
        feats=[]
        with (folder/'node').open('r',encoding='utf-8') as f:
            for line in f:
                a=line.split()
                if not a:
                    continue
                ids.append(int(a[0]))
                labels.append(a[-1])
                feats.append(np.fromstring(' '.join(a[1:-1]),sep=' ',dtype=np.float32))
        X=np.stack(feats)
        classes=sorted(set(labels),key=lambda x:int(x) if x.isdigit() else x)
        class_map={name:i for i,name in enumerate(classes)}
        y=np.array([class_map[name] for name in labels],dtype=np.int64)
        idx_map={node:i for i,node in enumerate(ids)}
        edges_raw=np.loadtxt(folder/'link',dtype=np.int64).reshape(-1,2)
        src=[]
        dst=[]
        for a,b in edges_raw:
            if int(a) not in idx_map or int(b) not in idx_map:
                raise ValueError(f'Link contains unknown node {a},{b}')
            src.append(idx_map[int(a)])
            dst.append(idx_map[int(b)])
        n=len(y)
        adj=sp.coo_matrix((np.ones(len(src),dtype=np.float32),(src,dst)),shape=(n,n)).tocsr()
        adj=adj.maximum(adj.T)
        adj=(adj+sp.eye(n,dtype=np.float32,format='csr')).tocsr()
        degree=np.asarray(adj.sum(axis=1)).ravel()
        scale=np.power(degree,-0.5)
        adj=sp.diags(scale)@adj@sp.diags(scale)
        adj=adj.tocoo()
        ix=torch.tensor(np.vstack((adj.row,adj.col)),dtype=torch.long)
        A=torch.sparse_coo_tensor(ix,torch.tensor(adj.data,dtype=torch.float32),(n,n)).coalesce()
        totals=X.sum(axis=1,keepdims=True)
        X=X/np.where(totals==0,1,totals)
        count_train=20
        count_test={'cora':150,'citeseer':200,'pubmed':200}[self.dataset_name]
        count_val={'cora':10,'citeseer':20,'pubmed':100}[self.dataset_name]
        rng=np.random.default_rng(self.seed)
        train=[]
        test=[]
        val=[]
        for i in range(len(classes)):
            indices=np.flatnonzero(y==i)
            if len(indices)<count_train+count_test+count_val:
                raise ValueError(f'Not enough examples for class {classes[i]}: {len(indices)}')
            rng.shuffle(indices)
            train.extend(indices[:count_train].tolist())
            test.extend(indices[count_train:count_train+count_test].tolist())
            val.extend(indices[count_train+count_test:count_train+count_test+count_val].tolist())
        train=np.array(train,dtype=np.int64)
        test=np.array(test,dtype=np.int64)
        val=np.array(val,dtype=np.int64)
        rng.shuffle(train)
        rng.shuffle(test)
        rng.shuffle(val)
        graph={'node':idx_map,'X':torch.from_numpy(X.copy()).float(),'y':torch.from_numpy(y),'utility':{'A':A},'classes':classes,'edge_count':len(src)}
        split={'idx_train':torch.from_numpy(train),'idx_test':torch.from_numpy(test),'idx_val':torch.from_numpy(val)}
        return {'graph':graph,'train_test_val':split}
