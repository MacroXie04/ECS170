# Stage 5: GCN for node classification (cora, citeseer, pubmed)

A two-layer graph convolutional network (Kipf & Welling 2017) written from scratch in PyTorch (no graph library):
`X -> GraphConv(16) -> ReLU -> Dropout(0.5) -> GraphConv(classes) -> softmax (inside the cross-entropy loss)`, with
`A_hat = D^-1/2 (A + I) D^-1/2`, Adam (lr 0.01), L2 5e-4 on the first layer, 200 epochs, best epoch picked on validation accuracy.

## Code
- `local_code/stage_5_code/Dataset_Loader_Node_Classification.py`: reads `node` / `link`, builds `A_hat`, samples the splits
- `local_code/stage_5_code/Method_GCN.py`: graph convolution layer, GCN (also MLP / SGC switches), training loop
- `local_code/stage_5_code/Setting_Node_Classification.py`, `Evaluate_Metrics.py`: setting and metrics (same metrics and result saver as stage 2, copied so that stage 5 does not depend on stage 2 files)

## Data and splits
Put the instructor files in `data/stage_5_data/<cora|citeseer|pubmed>/` (`node`, `link`). Splits follow the stage ReadMe: random,
per class. Train: 20 per class. Test: 150 per class (cora, 1050 nodes), 200 per class (citeseer 1200, pubmed 600). Validation: 500 random
nodes from the rest, used only for learning curves and the best-epoch choice. The seed sets the sampling and the initialisation.

## Run (from `script/stage_5_script/`)
```
python script_gcn.py cora|citeseer|pubmed|all        # train + test + learning curves (seed 2)
python script_gcn_experiments.py cora|citeseer|pubmed|all   # 10 seeds: MLP vs GCN, layers, hidden size, dropout, weight decay
python script_gcn_paper_comparison.py                # 10 seeds: GCN vs SGC, balanced test vs natural-mix accuracy, paper numbers
python script_gcn_embedding.py cora                  # t-SNE of raw features vs learned hidden embedding
```
`DEVICE=cpu` forces the CPU; `EPOCHS=` / `SEEDS=` shorten runs. Everything runs on a CPU in seconds to a minute (Pubmed is the slowest).
Only CUDA is used when available: the sparse products are not reliably supported on Apple MPS.
Outputs go to `result/stage_5_result/`.
