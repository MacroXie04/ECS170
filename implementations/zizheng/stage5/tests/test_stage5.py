"""Check graph preprocessing, required splits, gradients and label isolation."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader, sparse_tensor
from local_code.stage_5_code.Method_GCN import GraphConvolution, Method_GCN
from local_code.stage_5_code.Setting import TEST_PER_CLASS, make_split


class Stage5Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_instructor_loader_mapping_and_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cora").mkdir()
            (root / "cora" / "node").write_text("40 1 1 B\n10 0 2 A\n99 0 0 B\n")
            (root / "cora" / "link").write_text("40 10\n10 40\n40 10\n")
            graph = Dataset_Loader(root, "cora").load()
        self.assertEqual(graph["node_ids"].tolist(), ["40", "10", "99"])
        self.assertEqual(graph["classes"], ["A", "B"])
        self.assertEqual(graph["labels"].tolist(), [1, 0, 1])
        expected_features = torch.tensor([[0.5, 0.5], [0.0, 1.0], [0.0, 0.0]])
        torch.testing.assert_close(graph["features"], expected_features)
        expected_adjacency = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(graph["adjacency"].to_dense(), expected_adjacency)
        self.assertEqual(graph["statistics"]["undirected_edges_without_self_loops"], 1)

    def test_required_random_splits(self):
        for name, class_count in [("cora", 7), ("citeseer", 6), ("pubmed", 3)]:
            labels = np.repeat(np.arange(class_count), 500)
            split = make_split(labels, name, 170)
            repeat = make_split(labels, name, 170)
            changed = make_split(labels, name, 171)
            for group in ["train", "val", "test"]:
                np.testing.assert_array_equal(split[group], repeat[group])
            self.assertFalse(np.array_equal(split["train"], changed["train"]))
            np.testing.assert_array_equal(np.bincount(labels[split["train"]]), np.full(class_count, 20))
            np.testing.assert_array_equal(np.bincount(labels[split["test"]]), np.full(class_count, TEST_PER_CLASS[name]))
            if name == "citeseer":
                np.testing.assert_array_equal(np.bincount(labels[split["val"]]), np.full(class_count, 50))
            else:
                self.assertEqual(len(split["val"]), 500)
            combined = np.concatenate([split["train"], split["val"], split["test"]])
            self.assertEqual(len(np.unique(combined)), len(combined))

    def test_sparse_convolution_matches_dense_formula_and_gradient(self):
        features = torch.tensor([[1.0, 0.5], [0.2, 1.0]])
        adjacency = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        layer = GraphConvolution(2, 3)
        output = layer(features, adjacency.to_sparse())
        expected = adjacency @ features @ layer.weight
        torch.testing.assert_close(output, expected)
        sparse_output = layer(features.to_sparse().coalesce(), adjacency.to_sparse())
        torch.testing.assert_close(sparse_output, expected)
        output.square().sum().backward()
        self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_test_labels_do_not_affect_training_or_checkpoint(self):
        features = torch.tensor([[1., 0.], [0., 1.], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.3, 0.7]])
        adjacency = sparse_tensor(sp.eye(6, dtype=np.float32))
        split = {"train": np.array([0, 1]), "val": np.array([2, 3]), "test": np.array([4, 5])}
        labels = torch.tensor([0, 1, 0, 1, 0, 1])
        changed = labels.clone()
        changed[split["test"]] = 1 - changed[split["test"]]
        fitted = []
        for target in [labels, changed]:
            torch.manual_seed(170)
            model = Method_GCN(2, 2, hidden_size=4)
            history, best_epoch = model.fit(features, adjacency, target, split, epochs=5)
            losses = []
            for row in history:
                losses.append(row["val_loss"])
            self.assertEqual(best_epoch, int(np.argmin(losses)) + 1)
            fitted.append((model, history, best_epoch))
        self.assertEqual(fitted[0][1:], fitted[1][1:])
        for name, value in fitted[0][0].state_dict().items():
            torch.testing.assert_close(value, fitted[1][0].state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
