# Stage 5 source materials

The data and starting loader come from the links in the instructor's ECS 170
Fall 2026 project description, page 5.

- [Instructor dataset](https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view)
  (`stage_5_data.zip`, SHA-256
  `aa65177f3b07cf8326e100323178fb4f5cca3a95505b358bfe8bfa5684bfdf0d`).
- [Instructor loader](https://drive.google.com/file/d/1Lfgnj6JtIab2dbbkw9E-EoXmcRp1kU5o/view)
  (`Dataset_Loader_Node_Classification.py`, original SHA-256
  `ea47134625a400328d061cb6fb972f0a1e6c43de4a537a5f4ca7f2b0fd4625fd`).
- [Report template](https://docs.google.com/document/d/1fLUhtUe_Rm4x-sL4N-LxBJ57k0enaCEnQNvWwTUkNY0/edit).
- [Kipf and Welling, ICLR 2017](https://arxiv.org/pdf/1609.02907),
  particularly the propagation rule and page 7, Table 2, random-split row.
- [Authors' implementation](https://github.com/tkipf/gcn), used to check
  normalization and training settings.
- Instructor's Canvas message, December 1, 2026: comparable accuracy to the
  paper's random-split means, Citeseer 67.9%, Cora 80.1%, Pubmed 78.9%.

The two downloaded files were checked against the user's Downloads copies and
matched exactly. Raw data, the original loader and the dataset ReadMe remain
local under the ignored `data/stage_5_data/` directory.

The adapted loader retains the instructor's copyright notice. It keeps the
node/link reading pipeline, node-ID mapping, undirected graph construction,
symmetric degree normalization and sparse conversion. Changes are:

1. Import the base class from this repository's `local_code` package.
2. Read rows incrementally and validate IDs/features instead of creating one
   large string matrix with `genfromtxt`.
3. Sort class names for reproducible integer labels; keep node IDs as strings.
4. Row-normalize features, as in the GCN paper; zero rows remain zero.
5. Use a binary undirected graph with self loops and the current sparse tensor API.
6. Return graph tensors and metadata; place the random split logic in `Setting.py`,
   as the supplied loader permits. Follow the dataset ReadMe's per-class counts
   instead of the loader's explicitly labeled example ranges.

The GCN layers and experiment workflow are implemented in PyTorch in this branch.
No PyTorch Geometric, DGL, pre-trained GCN or external model checkpoint is used.

## Retained Citeseer variant

Section 14, slide 15 lists APPNP among GNN variants; slides 13 and 16 describe
graph propagation and node-classification readouts. The retained Citeseer model
implements the APPNP recurrence directly with PyTorch sparse operations:

- [Klicpera et al., Predict then Propagate, ICLR 2019](https://arxiv.org/abs/1810.05997).
- [Authors' reference implementation](https://github.com/gasteigerjo/ppnp),
  consulted for the propagation equation and dropout/regularization settings.

The final branch retains its own GCN implementation and Citeseer GCN baseline.
APPNP is identified explicitly in the code, results and report. Its L2-normalized
input uses the original feature values retained by the adapted loader. No
external checkpoint, extra real training label, pseudo label or feature graph
is used in the retained model. Exploratory test comparisons and their limits
are recorded in `result/stage_5_result/experiment_history.json`.
