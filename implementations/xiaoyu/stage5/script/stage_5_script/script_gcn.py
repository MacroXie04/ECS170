import sys
import json
import csv
import random
import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from local_code.stage_5_code.Dataset_Loader import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Setting_Graph import Setting_Graph
from local_code.stage_5_code.Evaluate_GCN import Evaluate_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver


def run_experiment(dataset='cora',hidden_dims=(16,),epochs=160,lr=0.01,dropout=0.5,weight_decay=0.0005,seed=170,patience=25,name='baseline'):
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data=Dataset_Loader(dataset,'citation network',seed)
    data.dataset_source_folder_path=ROOT/'data'/'stage_5_data'/dataset
    loaded=data.load()
    graph=loaded['graph']
    split=loaded['train_test_val']
    count_class=len(graph['classes'])
    model=Method_GCN('graph convolutional network','',graph['X'].shape[1],count_class,tuple(hidden_dims),lr,epochs,patience,dropout,weight_decay)
    out=ROOT/'result'/'stage_5_result'/dataset/name
    saver=Result_Saver('result saver','')
    saver.result_destination_folder_path=out
    evaluation=Evaluate_GCN('accuracy and F1','')
    setting=Setting_Graph('stratified class-balanced partition','')
    setting.prepare(data,model,saver,evaluation)
    model.data=loaded
    metrics,result=setting.load_run_save_evaluate()
    report,cm=evaluation.details()
    out.mkdir(parents=True,exist_ok=True)
    config={'dataset':dataset,'hidden_dims':list(hidden_dims),'epochs_max':epochs,'epochs_run':len(model.history),'best_epoch':model.best_epoch,'learning_rate':lr,'dropout':dropout,'weight_decay':weight_decay,'seed':seed,'patience':patience,'train_count':len(split['idx_train']),'test_count':len(split['idx_test']),'val_count':len(split['idx_val']),'class_count':count_class,'node_count':len(graph['y']),'feature_count':graph['X'].shape[1],'raw_directed_links':graph['edge_count'],'class_names':graph['classes']}
    with (out/'run_config.json').open('w') as f:
        json.dump(config,f,indent=2)
    with (out/'metrics.json').open('w') as f:
        json.dump(metrics,f,indent=2)
    with (out/'split_indices.json').open('w') as f:
        json.dump({k:v.tolist() for k,v in split.items()},f)
    with (out/'training_history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(model.history[0]))
        writer.writeheader()
        writer.writerows(model.history)
    np.savetxt(out/'confusion_matrix.csv',cm,fmt='%d',delimiter=',')
    (out/'classification_report.txt').write_text(report)
    np.save(out/'node_embeddings.npy',result['embeddings'])
    torch.save(model.state_dict(),out/'gcn_weights.pt')
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.5))
    ep=[item['epoch'] for item in model.history]
    for ax,k1,k2,t in [(axs[0],'train_loss','val_loss','Loss'),(axs[1],'train_accuracy','val_accuracy','Accuracy')]:
        ax.plot(ep,[item[k1] for item in model.history],label='Training')
        ax.plot(ep,[item[k2] for item in model.history],label='Validation')
        ax.axvline(model.best_epoch,linestyle=':',color='gray',label='Best epoch')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(t)
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle(f'{dataset.upper()} | GCN {"-".join(map(str,hidden_dims))}')
    fig.tight_layout()
    fig.savefig(out/'learning_curve.png',dpi=150)
    plt.close(fig)
    print(f'{dataset} {name}: test accuracy={metrics["accuracy"]:.4f} macro F1={metrics["f1_macro"]:.4f} best epoch={model.best_epoch}',flush=True)
    return {'dataset':dataset,'name':name,'hidden_dims':'-'.join(map(str,hidden_dims)),'best_epoch':model.best_epoch,**metrics}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['cora','citeseer','pubmed'],default='cora')
    p.add_argument('--hidden-dims',nargs='+',type=int,default=[16])
    p.add_argument('--epochs',type=int,default=160)
    p.add_argument('--lr',type=float,default=0.01)
    p.add_argument('--seed',type=int,default=170)
    p.add_argument('--dropout',type=float,default=0.5)
    p.add_argument('--weight-decay',type=float,default=0.0005)
    p.add_argument('--patience',type=int,default=25)
    p.add_argument('--run-name',default='baseline')
    args=p.parse_args()
    run_experiment(args.dataset,args.hidden_dims,args.epochs,args.lr,args.dropout,args.weight_decay,args.seed,args.patience,args.run_name)
