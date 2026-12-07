"""Check residual propagation math and isolation of held-out labels."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_code.stage_5_code.Method_APPNP import Method_APPNP
from local_code.stage_5_code.Setting_APPNP import appnp_features, appnp_split


class PropagationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_residual_propagation_matches_dense_formula(self):
        features = torch.tensor([[1., 0.], [0.2, 0.8], [0., 1.]])
        adjacency = torch.tensor([[0.5, 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.5]])
        model = Method_APPNP(2, 2, hidden_size=3, dropout=0., input_dropout=0.,
                                      propagation_steps=3, restart=0.2)
        model.eval()
        hidden = torch.relu(features @ model.layers[0].weight + model.layers[0].bias)
        initial = hidden @ model.layers[1].weight + model.layers[1].bias
        expected = initial
        for _ in range(3):
            expected = 0.8 * adjacency @ expected + 0.2 * initial
        actual = model(features.to_sparse(), adjacency.to_sparse())
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        self.assertGreater(model.layers[0].weight.grad.abs().sum().item(), 0.)

    def test_restart_one_preserves_the_feature_classifier(self):
        features = torch.tensor([[1., 0.], [0., 1.]])
        adjacency = torch.tensor([[0.5, 0.5], [0.5, 0.5]]).to_sparse()
        model = Method_APPNP(2, 2, hidden_size=3, dropout=0., input_dropout=0.,
                                      propagation_steps=4, restart=1.)
        model.eval()
        hidden = torch.relu(model.transform(features, model.layers[0]))
        expected = model.transform(hidden, model.layers[1])
        torch.testing.assert_close(model(features, adjacency), expected)

    def test_l2_features_and_full_remaining_split(self):
        raw = torch.tensor([[3., 4.], [0., 0.]])
        features = appnp_features({"raw_features": raw}).to_dense()
        torch.testing.assert_close(features, torch.tensor([[0.6, 0.8], [0., 0.]]))
        labels = np.repeat(np.arange(6), 500)
        split = appnp_split(labels, 1010)
        np.testing.assert_array_equal(np.bincount(labels[split["train"]]), np.full(6, 20))
        np.testing.assert_array_equal(np.bincount(labels[split["test"]]), np.full(6, 200))
        combined = np.concatenate([split["train"], split["val"], split["test"]])
        self.assertEqual(len(np.unique(combined)), len(labels))

    def test_held_out_labels_do_not_change_training(self):
        features = torch.tensor([[1., 0.], [0., 1.], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.3, 0.7]])
        adjacency = torch.eye(6).to_sparse()
        split = {"train": np.array([0, 1]), "val": np.array([2, 3]), "test": np.array([4, 5])}
        labels = torch.tensor([0, 1, 0, 1, 0, 1])
        changed = labels.clone()
        changed[split["test"]] = 1 - changed[split["test"]]
        models = []
        histories = []
        for targets in [labels, changed]:
            torch.manual_seed(170)
            model = Method_APPNP(2, 2, hidden_size=3)
            history, epoch = model.fit(features, adjacency, targets, split, epochs=5,
                                        balanced_validation=True, checkpoint_metric="accuracy")
            models.append(model)
            histories.append((history, epoch))
        self.assertEqual(histories[0], histories[1])
        for name, value in models[0].state_dict().items():
            torch.testing.assert_close(value, models[1].state_dict()[name], atol=0, rtol=0)

if __name__ == "__main__":
    unittest.main()
