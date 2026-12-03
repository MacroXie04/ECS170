import csv
from pathlib import Path
from script_gcn import run_experiment,ROOT

runs=[]
for dataset in ('cora','citeseer','pubmed'):
    runs.append(run_experiment(dataset=dataset,hidden_dims=(16,),name='baseline'))
    runs.append(run_experiment(dataset=dataset,hidden_dims=(32,16),name='three_layer'))

out=ROOT/'result'/'stage_5_result'/'experiments_summary.csv'
with out.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(runs[0]))
    writer.writeheader()
    writer.writerows(runs)
