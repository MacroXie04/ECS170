# Stage 5: GCN node classification

Use Python 3.13 and install this stage's pinned dependencies from the `ECS170`
repository root:

```bash
python -m pip install -r local_code/stage_5_code/requirements.txt
```

The completed experiments used Python 3.13.12, PyTorch 2.15.0, NumPy 2.5.5,
SciPy 1.18.1, scikit-learn 1.9.1, and Matplotlib 3.11.2. These versions are
separate from the repository's Stage 2 dependency pins.

Then run:

```bash
python run_stage5.py --output-dir result/stage_5_result --device cpu
```

The default data source is `../Project/Datasets/stage_5_data.zip`. Use
`--data-zip PATH` if it is elsewhere. The script reads the ZIP directly and
does not copy the dataset into Git.

For each of Cora, CiteSeer, and PubMed, the script samples a fixed,
class-stratified split with 20 training nodes per class and the instructor's
required test count (150 per class for Cora, 200 for the others). It reserves
10 additional nodes per class for validation; this is the largest equal
per-class validation sample that fits Cora's smallest class. The three sets
are disjoint. Baseline and deeper models use the same split and model seed.

The GCN uses raw node features and a sparse graph built as in the instructor's
loader: symmetrize the links, add an identity matrix, and normalize by
`D^-1/2 A D^-1/2`. Two graph-convolution layers are compared with three layers
at a fixed hidden width. Adam minimizes cross-entropy on training nodes.
Validation loss chooses the checkpoint and stopping epoch; the test labels
are evaluated only after training. The comparison is fixed before the run.

The output directory contains:

- `experiment_results.json`: settings, split counts and seeds, epoch losses,
  Accuracy, macro Precision/Recall/F1, and per-class diagnostics.
- `splits/*.npz`: exact training, validation, and test row indices.
- `plots/*.png`: training and validation loss curves for each model and dataset.

Run `python run_stage5.py --help` for other settings. `--device mps` uses
weighted edge aggregation where sparse matrix multiplication is unavailable;
`--device cuda` uses sparse matrix multiplication. CPU is the default.
