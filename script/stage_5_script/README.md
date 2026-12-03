# ECS 170 Stage 5 | Zizheng Wang

This implementation learns node embeddings and classifies Cora, Citeseer and
Pubmed nodes with a custom PyTorch GCN. It follows the course template and
adapts the instructor's `Dataset_Loader_Node_Classification.py`.

The graph convolution computes `Ahat @ (X @ W)` with a sparse adjacency matrix.
The baseline has two graph convolution layers, ReLU, 16 hidden units, dropout
0.5, Xavier initialization and Adam with learning rate 0.01. Only the first
layer receives an L2 penalty. Validation cross-entropy selects the checkpoint;
the test labels do not participate in training or model selection.
Citeseer also uses sparse input features and applies input dropout to stored
nonzero values, avoiding large dense feature multiplications.

| Dataset | Selected GCN | Mean test accuracy | Sample SD | SEM | Professor's reference mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Cora | hidden32 | 81.33% | 0.83 pp | 0.26 pp | 80.1% |
| Citeseer | hidden64 | 66.48% | 1.98 pp | 0.63 pp | 67.9% |
| Pubmed | hidden32 | 79.67% | 1.65 pp | 0.52 pp | 78.9% |

These are means over all ten prescribed final runs per dataset. Cora and
Pubmed exceed the reference means. Citeseer remains 1.42 percentage points
below its reference mean; we do not claim that all three scores exceed the references.

## Data and partitions

Put the instructor's `cora`, `citeseer` and `pubmed` folders directly inside
`data/stage_5_data/`, each with `node` and `link` files. The raw data and original
loader are ignored by Git. Source links, hashes and loader adaptations are
documented in [PROVENANCE.md](PROVENANCE.md).

| Dataset | Nodes | Features | Classes | Training | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | 2,708 | 1,433 | 7 | 140 | 500 | 1,050 |
| Citeseer | 3,312 | 3,703 | 6 | 120 | 174 | 1,200 |
| Pubmed | 19,717 | 500 | 3 | 60 | 500 | 600 |

Training uses 20 nodes per class. The test set has 150 nodes per class for
Cora and 200 per class for Citeseer/Pubmed, following the dataset ReadMe.
Validation is drawn from the remaining nodes. Citeseer uses 29 validation
nodes per class, the available count in its smallest remaining class.
All three sets are disjoint. Full-graph features and edges remain available
for transductive propagation.

## Experiments and selection

We compare `baseline`, `hidden32`, `depth3`, `no_dropout` and `no_edges`.
The last control removes citation information and is equivalent to an MLP;
it is excluded from GCN selection. Citeseer also compares `hidden64`, `low_l2`
(hidden32 with L2 0.00005) and `tfidf` (hidden32 with label-free smoothed IDF
weighting, then row normalization).

Each dataset uses three matched tuning splits. The GCN with the highest mean
validation accuracy is selected; ties use lower mean validation loss. The
selection is saved before testing, and the selected configuration is extended
to ten prescribed splits. Cora/Pubmed use seeds 170-179 and at most 200 epochs;
Citeseer uses 370-379 and at most 500 epochs. Every run restores its minimum
validation-loss checkpoint, with patience 30. Each seed controls both the
sampled nodes and the model initialization.

Citeseer's initial 200-epoch pilot scored 66.11% mean test accuracy. Extending
training to 500 epochs on seeds 270-279 scored 65.74%. Those tuning validation
sets contained only 6, 2 and 7 AI-class nodes among 500 nodes. The final
class-balanced validation experiment and added candidates were prescribed in
`citeseer_final_plan.json` before its test evaluation. Both pilots are retained
under `result/stage_5_result/pilot/`; they are not pooled with the final runs.

The professor's reference means from the GCN paper's random-split row are
Cora 80.1%, Citeseer 67.9%, Pubmed 78.9%. The paper's +/- values are standard
errors (SEM). Our summaries retain both sample SD and SEM. The course test
counts and Citeseer data version differ from the paper, so this is a reference
comparison with a different evaluation sample.

## Run

The recorded training environment is Python 3.9.6 on CPU. From the repository root:

```bash
python -m pip install -r script/stage_5_script/requirements.txt
python script/stage_5_script/script_gcn.py --smoke --output /tmp/ecs170-stage5-smoke
python script/stage_5_script/script_gcn.py --phase train --output /tmp/ecs170-stage5-rerun
python script/stage_5_script/script_gcn.py --phase evaluate --output /tmp/ecs170-stage5-rerun
python tests/audit_stage5.py --output /tmp/ecs170-stage5-rerun
python -m unittest discover -s tests -p 'test_stage*.py' -v
```

Choose a fresh output path for training. Existing runs are not overwritten.
`--resume` can retain completed training runs after checking their data and
settings. An incomplete run or an already tested run is rejected.
Use `--dataset cora`, `--dataset citeseer` or `--dataset pubmed` to run one dataset.
Use `--data` for a different data root. With no `--phase`, the script trains,
selects, evaluates and plots. Scripts can also be run directly from their own
directory. `--phase plot` regenerates figures and the comparison CSV from saved
results without retraining or evaluating tests again.

## Saved outputs

Each run stores `record.json`, `history.csv`, `model.pt`, `split.npz` and
`predictions.npz`. The first seed of each selected configuration also stores
`embeddings.npz` with full-graph hidden vectors and original node IDs.
Dataset folders contain `selection.json` and `summary.json`; the result root
contains `comparison.csv`, `learning_curves.png`, `embeddings.png` and `audit.json`.
The embedding plot is a PCA view of test nodes, colored by their actual labels
after training; the labels are not inputs to PCA.

The audit independently reloads all final experiment checkpoints, verifies the
source hashes, splits, class counts and checkpoint epochs, and recomputes test
predictions, metrics, embeddings and aggregate summaries. The two pilots have
their own retained audit records.

## Report and review

The separate PDF follows the instructor's report sections and five-page limit.
To rebuild it after the result audit, install `requirements-report.txt` and run:

```bash
python script/stage_5_script/build_report.py --team-info ../ECS170_Stage5Report/team_info.json --output ../ECS170_Stage5Report/ECS170_Stage5_Report_ZzW.pdf
```

The local team information JSON stays outside the repository. See
[REVIEW_ZH.md](REVIEW_ZH.md) for the Chinese code walkthrough and experiment notes.
