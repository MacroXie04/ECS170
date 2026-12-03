# ECS 170 - Stage 5: Graph Node Classification

GCN models for node classification on Cora, Citeseer and Pubmed, implemented in PyTorch.

> **Source-only download:** This ZIP contains Python code and README files only. Dataset files, trained weights, saved metrics and reports are not included. Before running, place the `node` and `link` files for Cora, Citeseer, and Pubmed under `data/stage_5_data/<dataset>/`. Experiment results will be created by the scripts.

## Datasets

Each dataset contains a `node` file (node ID, features, class label) and a `link` file (edges). Place the data in `data/stage_5_data/` before running the scripts.

| Dataset | Nodes | Features | Classes | Train | Test |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 1,433 | 7 | 140 | 1,050 |
| Citeseer | 3,312 | 3,703 | 6 | 120 | 1,200 |
| Pubmed | 19,717 | 500 | 3 | 60 | 600 |

The data loader randomly selects **20 training nodes per class** and the corresponding **150/200/200 test nodes per class**, with no overlap. A small validation set is selected from unused nodes for checkpoint selection. Seed 170 is used by default. Test labels are not used during model training or model selection.

## Installation

Python 3 and the following packages are required:

```bash
python -m pip install torch numpy scipy scikit-learn matplotlib
```

## Run

Open the project root in PyCharm, then run a script inside `script/stage_5_script/`. No working-directory changes are required.

```bash
python script/stage_5_script/script_cora.py
python script/stage_5_script/script_citeseer.py
python script/stage_5_script/script_pubmed.py
```

To compare network depth on all three datasets:

```bash
python script/stage_5_script/script_experiments.py
```

To set your own configuration:

```bash
python script/stage_5_script/script_gcn.py --dataset cora --hidden-dims 32 16 --epochs 160 --lr 0.01 --run-name custom
```

## Model and experiment settings

The baseline uses a two-layer graph convolutional network, with 16 hidden units, ReLU, dropout 0.5, Adam, learning rate 0.01 and weight decay 0.0005. The second experiment uses three graph convolutional layers with hidden dimensions 32 and 16. The adjacency matrix is symmetrized, self-loops are added, and symmetric degree normalization is applied. Node features are row-normalized.

The training loop optimizes cross-entropy on training nodes only. Validation loss is used to select the final checkpoint, with patience 25 and a maximum of 160 epochs. Accuracy, macro/micro/weighted precision, recall and F1 are calculated on the specified test nodes.

## Project files

- `local_code/stage_5_code/Dataset_Loader.py`: graph construction, normalization and class-balanced partitions
- `Method_GCN.py`: GCN layers, node embeddings and optimization
- `Setting_Graph.py`: experiment setting
- `Evaluate_GCN.py`: classification metrics
- `Result_Saver.py`: prediction serialization
- `script/stage_5_script/script_gcn.py`: single-experiment runner
- `script/stage_5_script/script_experiments.py`: network-depth comparisons

Each experiment saves the configuration, split indices, model checkpoint, node embeddings, training history, loss/accuracy curves, confusion matrix, predictions and classification report under `result/stage_5_result/<dataset>/<run_name>/`. The experiment summary is saved as `experiments_summary.csv`.

## Results

See `result/stage_5_result/experiments_summary.csv` for the measured accuracy and F1 scores. The `baseline` and `three_layer` folders contain the full metrics and learning curves. The depth comparison changes the architecture; the datasets and sampling seed remain the same.

## Notes

This is transductive node classification: the full graph and features are available during message passing, but only the sampled training labels are used for gradients. The separate test labels are used for final evaluation. Results can vary with random sampling, initialization and PyTorch environment.


## Ten random-split experiments

A second set of experiments repeats node classification for 10 different class-balanced random splits (seeds 170-179). The repeated-run model keeps two GCN layers with Adam (LR 0.01), L2 regularization 0.0005, dropout 0.5, and up to 160 epochs. To speed up repeated training, the first normalized aggregation A_norm @ X is cached and input dropout is omitted; dropout is still applied between graph-convolution layers. This changes the regularization behavior compared with `script_gcn.py`, so the new results are reported separately and should not be described as exact reruns of the original baseline.

| Dataset | Repeated-run hidden units | Mean test accuracy | Standard error | Paper random-split reference |
|---|---:|---:|---:|---:|
| Cora | 16 | 80.57% | ±0.30% | 80.1% ±0.5% |
| Citeseer | 32 | 66.49% | ±0.41% | 67.9% ±0.5% |
| Pubmed | 16 | 79.03% | ±0.80% | 78.9% ±0.7% |

For Citeseer, the 16-hidden-unit repeated-run baseline is 66.04% ±0.49% (mean ± standard error); switching to 32 units yields 66.49% ±0.41%.

To repeat these runs from the project root:

```bash
python script/stage_5_script/script_multiseed.py --datasets cora citeseer pubmed --configs baseline --seeds 170 171 172 173 174 175 176 177 178 179 --epochs 160 --save-models
python script/stage_5_script/script_multiseed.py --datasets citeseer --configs width32 --seeds 170 171 172 173 174 175 176 177 178 179 --epochs 160 --save-models
```

Saved results are in `result/stage_5_result/multiseed/`. `runs.csv` contains per-seed accuracy/F1, `summary.csv` contains summary statistics; per-seed folders contain weights, selected epoch, split indices and training history. The paper uses 10 random splits, but its test partitions are not identical to the course's class-balanced 1,050 / 1,200 / 600 node test sets, so this is a reference comparison, not a strict replication. The test set is not used for selecting checkpoints.


## Citeseer ensemble and graph smoothing

This additional experiment averages class probabilities from three independently initialized two-layer GCNs on each random split. Each model uses 32 hidden units, Adam (LR 0.01), dropout 0.5, weight decay 0.0005, and up to 160 epochs. The checkpoint for each run is chosen by validation loss.

`script/stage_5_script/script_citeseer_ensemble.py` runs the ten class-balanced splits (seeds 170–179) and saves model weights, training histories, probabilities, and evaluation results.

`script/stage_5_script/script_citeseer_smoothing.py` applies one step of graph propagation to the ensemble probabilities, using known training-node labels only. The blending parameter is selected on validation nodes; this run uses `alpha=0.5`. The true labels of test nodes are never used in the propagation.

| Method | Mean test accuracy ± SEM | Macro F1 |
|---|---:|---:|
| Single two-layer GCN | 66.49% ± 0.41% | 65.80% |
| Three-GCN ensemble | 66.80% ± 0.42% | 66.14% |
| Ensemble + graph smoothing | **66.90% ± 0.41%** | **66.21%** |

The final Citeseer score is 1.0 percentage point below the paper reference of 67.9% ± 0.5%. The ensemble and smoothing steps are additional processing, not a single-model replication of the paper. Results are in `result/stage_5_result/citeseer_ensemble/` and `result/stage_5_result/citeseer_smoothing/`.

Run these from the project root:

```bash
python script/stage_5_script/script_citeseer_ensemble.py
python script/stage_5_script/script_citeseer_smoothing.py
```
