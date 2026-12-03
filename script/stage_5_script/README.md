# ECS 170 Stage 5 | Zizheng Wang

The course-template implementation includes an ordinary PyTorch GCN for all
three datasets. Cora and Pubmed retain that model. Citeseer retains APPNP,
the residual propagation variant listed on Section 14, slide 15. Its ordinary
GCN baseline and ablations remain under `result/stage_5_result/baselines/citeseer/`.
The instructor's supplied loader is adapted in place; see [PROVENANCE.md](PROVENANCE.md).

| Dataset | Retained model | Ten-run mean accuracy | Sample SD | SEM | Reference mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Cora | GCN, hidden 32 | 81.33% | 0.83 pp | 0.26 pp | 80.1% |
| Citeseer | APPNP, hidden 64 | 67.28% | 2.03 pp | 0.64 pp | 67.9% |
| Pubmed | GCN, hidden 32 | 79.67% | 1.65 pp | 0.52 pp | 78.9% |

Citeseer remains **0.62 percentage points below** its reference mean. All ten
prescribed runs are included. Its ordinary GCN baseline averages 66.48%.
The retained Citeseer version was chosen after exploratory test comparisons
and the request to stop optimization. This is not an independent confirmatory
benchmark. `experiment_history.json` records those comparisons; redundant
prototype code and intermediate checkpoints have been removed.

## Models and data

`Method_GCN.py` computes `Ahat @ (X @ W)` using sparse graph propagation.
Two graph layers use ReLU and dropout. `Method_APPNP.py` instead computes
initial scores with two feature transformations, then repeats
`Z = 0.9 * Ahat @ Z + 0.1 * initial_scores` ten times. It shares the simple
training loop with GCN. No external GNN library or pretrained checkpoint is used.

Place the instructor's `cora`, `citeseer` and `pubmed` folders in
`data/stage_5_data/`, each containing `node` and `link`. These files remain ignored.

| Dataset | Training | Validation | Test | Seeds |
| --- | ---: | ---: | ---: | --- |
| Cora | 140 | 500 | 1,050 | 170-179 |
| Citeseer APPNP | 120 | 1,992 | 1,200 | 1010-1019 |
| Pubmed | 60 | 500 | 600 | 170-179 |
| Citeseer GCN baseline | 120 | 174 | 1,200 | 370-379 |

Every split has 20 training nodes per class and the ReadMe's test counts:
150/class for Cora and 200/class for Citeseer/Pubmed. Validation nodes come
from the remaining rows. The three sets are disjoint. All graph features and
edges are available for transductive propagation; only training labels enter
the optimization loss.

GCN uses L1 feature normalization, dropout 0.5, Adam at 0.01 and first-layer
L2 coefficient 0.0005. It restores minimum validation loss with patience 30.
The epoch limits are 200 for Cora/Pubmed and 500 for the Citeseer baseline.
The ordinary GCN ablations vary width, depth, dropout, edges, regularization
and feature weighting.

The fixed Citeseer APPNP uses L2 feature normalization, width 64, biases,
dropout 0.5 and first-layer L2 coefficient 0.05. It trains for at most 1,000
epochs with patience 100. Macro validation accuracy selects the checkpoint;
ties prefer lower macro cross-entropy. The remaining AI validation class has
only 29 nodes, so validation selection is noisy. Saved feature-search tables
show the earlier validation comparison; the entry point reproduces the fixed
retained configuration without searching for another model.

## Reproduce and inspect

From the repository root, using the recorded Python 3.9.6 CPU environment:

```bash
python -m pip install -r script/stage_5_script/requirements.txt
python script/stage_5_script/script_gcn.py --smoke --output /tmp/ecs170-stage5-smoke
python script/stage_5_script/script_gcn.py --phase train --output /tmp/ecs170-stage5-rerun
python script/stage_5_script/script_gcn.py --phase evaluate --output /tmp/ecs170-stage5-rerun
python tests/audit_stage5.py --output /tmp/ecs170-stage5-rerun
python -m unittest discover -s tests -p 'test_stage*.py' -v
```

Training requires a fresh output directory. `--resume` accepts completed,
untested runs only after checking data and settings. Use `--dataset` to select
one dataset and `--data` to change the data root. Running Citeseer includes
both its ordinary GCN baseline and fixed APPNP result. A full result audit
expects all three datasets and the baseline; smoke output is not a submission.

For the saved result, no retraining is needed:

```bash
python tests/audit_stage5.py
python script/stage_5_script/script_gcn.py --phase plot
```

Each retained run contains its settings, hashes, split, learning history,
checkpoint and predictions. The first selected seed also stores node
embeddings. The audit reloads **85 checkpoints**, checks the prescribed
partitions and checkpoint rules, and recomputes metrics and embeddings.

## Report

The four-page PDF and local team-information JSON remain in the separate
`ECS170_Stage5Report` folder beside the checkout. Student IDs are not committed.
To rebuild after a successful audit:

```bash
python -m pip install -r script/stage_5_script/requirements-report.txt
python script/stage_5_script/build_report.py --team-info /path/to/team_info.json --output /path/to/ECS170_Stage5_Report_ZzW.pdf
```

The report distinguishes GCN from APPNP, states the remaining accuracy gap,
and includes architecture, settings, learning curves, metrics, ablations,
embeddings, references and the branch's source-code link.
