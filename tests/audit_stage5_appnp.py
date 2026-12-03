"""Independently verify every saved Citeseer APPNP checkpoint and prediction."""

import csv
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_APPNP import Method_APPNP
from local_code.stage_5_code.Evaluate import Evaluate
from local_code.stage_5_code.Setting_APPNP import (
    CONFIGURATION, SEEDS, TRAINING, appnp_features, appnp_settings, appnp_split,
)


def audit_appnp(data_root, output):
    graph = Dataset_Loader(data_root, "citeseer").load()
    path = output / "citeseer"
    selection = json.loads((path / "selection.json").read_text())
    assert selection["selected"] == CONFIGURATION
    assert selection["seeds"] == SEEDS
    assert selection["configuration_fixed_before_this_evaluation"] is True
    assert selection["historical_family_selection_used_test_results"] is True
    lock = json.loads((path / "test_lock.json").read_text())
    assert lock["selection_sha256"] == hashlib.sha256((path / "selection.json").read_bytes()).hexdigest()
    assert lock["source_sha256"] == graph["statistics"]["source_sha256"]
    features = appnp_features(graph)
    labels = graph["labels"].numpy()
    records = []
    for seed in SEEDS:
        run_path = path / CONFIGURATION / f"seed_{seed}"
        record = json.loads((run_path / "record.json").read_text())
        assert record["seed"] == seed
        assert record["statistics"] == graph["statistics"]
        assert record["classes"] == graph["classes"]
        assert record["training"] == TRAINING
        assert record["smoke"] is False
        expected = appnp_split(labels, seed)
        with np.load(run_path / "split.npz") as saved:
            for group in ["train", "val", "test"]:
                np.testing.assert_array_equal(saved[group], expected[group])
                assert record["split_sizes"][group] == len(expected[group])
        split = expected
        combined = np.concatenate([split["train"], split["val"], split["test"]])
        assert len(np.unique(combined)) == len(labels)
        np.testing.assert_array_equal(np.bincount(labels[split["train"]]), np.full(6, 20))
        np.testing.assert_array_equal(np.bincount(labels[split["test"]]), np.full(6, 200))
        assert len(split["val"]) == 1992
        assert hashlib.sha256((run_path / "model.pt").read_bytes()).hexdigest() == lock["checkpoints"][str(seed)]
        checkpoint = torch.load(run_path / "model.pt", weights_only=True)
        assert checkpoint["settings"] == record["model_settings"] == appnp_settings(graph)
        model = Method_APPNP(**checkpoint["settings"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(features, graph["adjacency"])
            probabilities = torch.softmax(logits[split["test"]].double(), dim=1).numpy()
            node_losses = F.cross_entropy(logits[split["val"]], graph["labels"][split["val"]], reduction="none")
            correct = (logits[split["val"]].argmax(dim=1) == graph["labels"][split["val"]]).float()
            weights = torch.zeros(len(split["val"]))
            for class_index in range(6):
                mask = graph["labels"][split["val"]] == class_index
                weights[mask] = 1.0 / (6 * int(mask.sum()))
            val_loss = (weights * node_losses).sum().item()
            val_accuracy = (weights * correct).sum().item()
        np.testing.assert_allclose(val_loss, record["validation"]["val_loss"], rtol=1e-6)
        np.testing.assert_allclose(val_accuracy, record["validation"]["val_accuracy"], rtol=1e-6)
        with (run_path / "history.csv").open() as file:
            history = list(csv.DictReader(file))
        best = None
        for row in history:
            accuracy = float(row["val_accuracy"])
            loss = float(row["val_loss"])
            key = (-accuracy, loss)
            if best is None or key < best[0]:
                best = (key, int(row["epoch"]))
        assert best[1] == record["best_epoch"]
        assert len(history) == record["epochs_run"]
        assert len(history) <= TRAINING["epochs"]
        predicted = probabilities.argmax(axis=1)
        with np.load(run_path / "predictions.npz") as saved:
            np.testing.assert_array_equal(saved["node_row"], split["test"])
            np.testing.assert_array_equal(saved["node_id"], graph["node_ids"][split["test"]])
            np.testing.assert_array_equal(saved["true_y"], labels[split["test"]])
            np.testing.assert_array_equal(saved["pred_y"], predicted)
            np.testing.assert_allclose(saved["probabilities"], probabilities, atol=0, rtol=0)
        metrics = Evaluate(6).score(labels[split["test"]], predicted)
        assert record["test"] == metrics
        if seed == SEEDS[0]:
            with torch.no_grad():
                embeddings = model.node_embeddings(features, graph["adjacency"]).numpy()
            with np.load(run_path / "embeddings.npz") as saved:
                np.testing.assert_allclose(saved["embeddings"], embeddings, atol=0, rtol=0)
                np.testing.assert_array_equal(saved["node_id"], graph["node_ids"])
        records.append(record)
    summary = json.loads((path / "summary.json").read_text())["final"]
    assert summary["seeds"] == SEEDS and summary["runs"] == 10
    for metric in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
        values = []
        for record in records:
            values.append(record["test"][metric])
        np.testing.assert_allclose(summary[metric]["mean"], np.mean(values), rtol=1e-12)
        np.testing.assert_allclose(summary[metric]["sd"], np.std(values, ddof=1), rtol=1e-12)
        np.testing.assert_allclose(summary[metric]["sem"], np.std(values, ddof=1) / np.sqrt(10), rtol=1e-12)
    print("citeseer APPNP passed: 10 checkpoints, predictions, metrics and embeddings")
    return {"dataset": "citeseer_appnp", "checkpoints": 10, "status": "passed"}
