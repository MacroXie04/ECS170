"""Independently reload every saved checkpoint, split and test prediction."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Evaluate import Evaluate
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Setting import (
    DATASETS, EPOCH_LIMITS, TEST_PER_CLASS, configurations,
    final_seeds, make_split, model_features, model_inputs, summarize, validation_order, write_json,
)


def audit_dataset(data_root, output, name):
    graph = Dataset_Loader(data_root, name).load()
    dataset_path = output / name
    selection = json.loads((dataset_path / "selection.json").read_text())
    assert selection["test_used_for_selection"] is False
    tuning_seeds = final_seeds(name)[:3]
    assert selection["tuning_seeds"] == tuning_seeds
    selected = selection["selected"]
    records = []
    labels = graph["labels"].numpy()
    for config_name, configuration in configurations(name).items():
        seeds = tuning_seeds
        if config_name == selected:
            seeds = final_seeds(name)
        for seed in seeds:
            path = dataset_path / config_name / f"seed_{seed}"
            record = json.loads((path / "record.json").read_text())
            assert record["smoke"] is False
            assert record["max_epochs"] == EPOCH_LIMITS[name]
            assert record["statistics"] == graph["statistics"]
            assert record["classes"] == graph["classes"]
            expected_split = make_split(labels, name, seed)
            with np.load(path / "split.npz") as saved:
                split = {}
                for group in ["train", "val", "test"]:
                    split[group] = saved[group].copy()
                    np.testing.assert_array_equal(split[group], expected_split[group])
            combined = np.concatenate([split["train"], split["val"], split["test"]])
            assert len(np.unique(combined)) == len(combined)
            class_count = len(graph["classes"])
            np.testing.assert_array_equal(np.bincount(labels[split["train"]]), np.full(class_count, 20))
            np.testing.assert_array_equal(np.bincount(labels[split["test"]]), np.full(class_count, TEST_PER_CLASS[name]))
            if name == "citeseer":
                np.testing.assert_array_equal(np.bincount(labels[split["val"]]), np.full(class_count, 29))
            checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
            assert checkpoint["settings"] == record["model_settings"]
            model = Method_GCN(**checkpoint["settings"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            adjacency = model_inputs(graph, configuration)
            features = model_features(graph, configuration)
            representation = "sparse_coo" if features.is_sparse else "dense"
            assert record["input_representation"] == representation
            assert record["first_layer_l2"] == configuration.get("weight_decay", 0.0005)
            with torch.no_grad():
                logits = model(features, adjacency)
                val_loss = F.cross_entropy(logits[split["val"]], graph["labels"][split["val"]]).item()
                test_logits = logits[split["test"]]
                predicted = test_logits.argmax(dim=1).numpy()
            np.testing.assert_allclose(val_loss, record["validation"]["val_loss"], rtol=1e-6)
            with (path / "history.csv").open() as file:
                history = list(csv.DictReader(file))
            losses = []
            for row in history:
                losses.append(float(row["val_loss"]))
            assert record["best_epoch"] == int(np.argmin(losses)) + 1
            assert len(history) == record["epochs_run"]
            with np.load(path / "predictions.npz") as saved:
                np.testing.assert_array_equal(saved["node_row"], split["test"])
                np.testing.assert_array_equal(saved["node_id"], graph["node_ids"][split["test"]])
                np.testing.assert_array_equal(saved["true_y"], labels[split["test"]])
                np.testing.assert_array_equal(saved["pred_y"], predicted)
            metrics = Evaluate(class_count).score(labels[split["test"]], predicted)
            for metric in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
                np.testing.assert_allclose(record["test"][metric], metrics[metric], rtol=1e-12)
            assert record["test"]["confusion_matrix"] == metrics["confusion_matrix"]
            if config_name == selected and seed == final_seeds(name)[0]:
                with torch.no_grad():
                    embeddings = model.encode(features, adjacency).numpy()
                with np.load(path / "embeddings.npz") as saved:
                    np.testing.assert_allclose(saved["embeddings"], embeddings, rtol=1e-6)
                    np.testing.assert_array_equal(saved["node_id"], graph["node_ids"])
            records.append(record)
    candidates = []
    for comparison in selection["comparisons"]:
        config_name = comparison["configuration"]
        accuracies = []
        losses = []
        for record in records:
            if record["configuration"] == config_name and record["seed"] in tuning_seeds:
                accuracies.append(record["validation"]["val_accuracy"])
                losses.append(record["validation"]["val_loss"])
        np.testing.assert_allclose(comparison["mean_val_accuracy"], np.mean(accuracies))
        np.testing.assert_allclose(comparison["mean_val_loss"], np.mean(losses))
        if config_name != "no_edges":
            candidates.append(comparison)
    candidates.sort(key=validation_order)
    assert selected == candidates[0]["configuration"]
    saved_summary = json.loads((dataset_path / "summary.json").read_text())
    assert saved_summary == summarize(records, selection)
    print(name, "passed:", len(records), "checkpoints; selected", selected)
    return {"dataset": name, "checkpoints": len(records), "status": "passed"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "stage_5_data")
    parser.add_argument("--output", type=Path, default=ROOT / "result" / "stage_5_result")
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = []
    for name in ["cora", "pubmed"]:
        results.append(audit_dataset(args.data, args.output, name))
    baseline = audit_dataset(args.data, args.output / "baselines", "citeseer")
    baseline["dataset"] = "citeseer_gcn_baseline"
    results.append(baseline)
    from audit_stage5_appnp import audit_appnp
    results.append(audit_appnp(args.data, args.output))
    write_json(args.output / "audit.json", {"status": "passed", "datasets": results})


if __name__ == "__main__":
    main()
