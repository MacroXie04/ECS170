"""Adapt the instructor's Dataset_Loader_Node_Classification.py to this project.

Keep its node-ID mapping, undirected graph construction, symmetric adjacency
normalization and sparse PyTorch conversion. Read rows incrementally, sort class
names, normalize feature rows, and move the required random splits to Setting.
"""

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD (retained from the instructor's supplied loader)
# Adapted for Stage 5 by Zizheng Wang.

import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


def sparse_tensor(matrix):
    matrix = matrix.tocoo().astype(np.float32)
    indices = np.vstack((matrix.row, matrix.col)).astype(np.int64)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices), torch.from_numpy(matrix.data), matrix.shape,
    ).coalesce()


class Dataset_Loader(dataset):
    def __init__(self, root, name):
        super().__init__(name, "Instructor citation network")
        self.root = Path(root) / name

    def adj_normalize(self, matrix):
        """The instructor's symmetric degree normalization."""
        row_sums = np.asarray(matrix.sum(axis=1)).ravel()
        inverse_sqrt = np.zeros_like(row_sums, dtype=np.float32)
        positive = row_sums > 0
        inverse_sqrt[positive] = np.power(row_sums[positive], -0.5)
        scaling = sp.diags(inverse_sqrt)
        return scaling @ matrix @ scaling

    def sparse_mx_to_torch_sparse_tensor(self, matrix):
        return sparse_tensor(matrix)

    def load(self):
        node_ids = []
        feature_rows = []
        label_names = []
        with (self.root / "node").open() as file:
            for line_number, line in enumerate(file, start=1):
                fields = line.split()
                if len(fields) < 3:
                    raise ValueError(f"Invalid node row {line_number}")
                node_ids.append(fields[0])
                feature_rows.append(np.asarray(fields[1:-1], dtype=np.float32))
                label_names.append(fields[-1])

        features = np.stack(feature_rows)
        if not np.isfinite(features).all() or np.any(features < 0):
            raise ValueError("Features must be finite and nonnegative")
        raw_features = features.copy()
        row_sums = features.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        features = features / row_sums

        node_to_row = {}
        for row, node_id in enumerate(node_ids):
            if node_id in node_to_row:
                raise ValueError(f"Duplicate node ID: {node_id}")
            node_to_row[node_id] = row

        classes = sorted(set(label_names))
        class_to_index = {}
        for index, name in enumerate(classes):
            class_to_index[name] = index
        labels = []
        for name in label_names:
            labels.append(class_to_index[name])

        source_rows = []
        target_rows = []
        link_rows = 0
        with (self.root / "link").open() as file:
            for line in file:
                source, target = line.split()
                source_rows.append(node_to_row[source])
                target_rows.append(node_to_row[target])
                link_rows += 1
        node_count = len(node_ids)
        adjacency = sp.coo_matrix(
            (np.ones(link_rows, dtype=np.float32), (source_rows, target_rows)),
            shape=(node_count, node_count),
        ).tocsr()
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.data[:] = 1.0
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        edge_count = adjacency.nnz // 2
        adjacency_with_loops = adjacency + sp.eye(node_count, dtype=np.float32)
        normalized = self.adj_normalize(adjacency_with_loops)
        torch_adjacency = self.sparse_mx_to_torch_sparse_tensor(normalized)

        hashes = {}
        for filename in ["node", "link"]:
            hashes[filename] = hashlib.sha256((self.root / filename).read_bytes()).hexdigest()

        return {
            "name": self.dataset_name,
            "features": torch.from_numpy(features),
            "raw_features": torch.from_numpy(raw_features),
            "labels": torch.tensor(labels, dtype=torch.long),
            "adjacency": torch_adjacency,
            "node_ids": np.asarray(node_ids),
            "classes": classes,
            "statistics": {
                "nodes": node_count, "features": features.shape[1],
                "classes": len(classes), "input_link_rows": link_rows,
                "undirected_edges_without_self_loops": edge_count,
                "source_sha256": hashes,
            },
        }
