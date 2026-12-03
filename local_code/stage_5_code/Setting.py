"""Fixed data partitions, validation selection, and separately evaluated tests."""

import csv
import json
import math
import platform
import time

import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
import torch
from torch.nn import functional as F

from local_code.base_class.setting import setting
from .Dataset_Loader_Node_Classification import sparse_tensor
from .Evaluate import Evaluate
from .Method_GCN import Method_GCN


DATASETS = ["cora", "citeseer", "pubmed"]
TEST_PER_CLASS = {"cora": 150, "citeseer": 200, "pubmed": 200}
SEED_STARTS = {"cora": 170, "citeseer": 370, "pubmed": 170}
EPOCH_LIMITS = {"cora": 200, "citeseer": 500, "pubmed": 200}
CONFIGURATIONS = {
    "baseline": {"hidden_size": 16, "depth": 2, "dropout": 0.5, "use_edges": True},
    "hidden32": {"hidden_size": 32, "depth": 2, "dropout": 0.5, "use_edges": True},
    "depth3": {"hidden_size": 16, "depth": 3, "dropout": 0.5, "use_edges": True},
    "no_dropout": {"hidden_size": 16, "depth": 2, "dropout": 0.0, "use_edges": True},
    "no_edges": {"hidden_size": 16, "depth": 2, "dropout": 0.5, "use_edges": False},
}

CITESEER_CONFIGURATIONS = {
    "hidden64": {"hidden_size": 64, "depth": 2, "dropout": 0.5, "use_edges": True},
    "low_l2": {"hidden_size": 32, "depth": 2, "dropout": 0.5, "use_edges": True, "weight_decay": 0.00005},
    "tfidf": {"hidden_size": 32, "depth": 2, "dropout": 0.5, "use_edges": True, "tfidf": True},
}


def configurations(dataset_name):
    result = dict(CONFIGURATIONS)
    if dataset_name == "citeseer":
        result.update(CITESEER_CONFIGURATIONS)
    return result


def final_seeds(dataset_name):
    start = SEED_STARTS[dataset_name]
    return list(range(start, start + 10))


def validation_order(row):
    return -row["mean_val_accuracy"], row["mean_val_loss"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_split(labels, name, seed, validation_size=500):
    """Use exactly the per-class train/test counts in the dataset ReadMe."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train = []
    test = []
    remaining = []
    test_count = TEST_PER_CLASS[name]
    for class_index in np.unique(labels):
        indices = np.flatnonzero(labels == class_index)
        indices = rng.permutation(indices)
        if len(indices) < 20 + test_count:
            raise ValueError("Not enough nodes for the required per-class split")
        train.extend(indices[:20])
        test.extend(indices[20:20 + test_count])
        remaining.extend(indices[20 + test_count:])
    remaining = rng.permutation(remaining)
    if name == "citeseer":
        # The course test set is balanced. Keep every validation class represented.
        class_remaining = []
        validation_per_class = 50
        for class_index in np.unique(labels):
            class_rows = remaining[labels[remaining] == class_index]
            class_remaining.append(class_rows)
            validation_per_class = min(validation_per_class, len(class_rows))
        validation = []
        for class_rows in class_remaining:
            validation.extend(class_rows[:validation_per_class])
        validation = np.asarray(validation, dtype=np.int64)
    else:
        validation = remaining[:validation_size]
    if len(remaining) < validation_size:
        raise ValueError("Not enough remaining nodes for validation")
    return {
        "train": np.sort(np.asarray(train, dtype=np.int64)),
        "val": np.sort(validation),
        "test": np.sort(np.asarray(test, dtype=np.int64)),
    }


def model_inputs(graph, configuration):
    if configuration["use_edges"]:
        return graph["adjacency"]
    # Identity propagation removes graph information while keeping the classifier.
    return sparse_tensor(sp.eye(len(graph["labels"]), dtype=np.float32))


def model_features(graph, configuration):
    features = graph["features"]
    if not configuration.get("tfidf", False):
        if graph["name"] == "citeseer":
            return features.to_sparse().coalesce()
        return features
    document_count = features.shape[0]
    document_frequency = (features > 0).sum(dim=0).float()
    inverse_document_frequency = torch.log((document_count + 1) / (document_frequency + 1)) + 1
    weighted = features * inverse_document_frequency
    row_sums = weighted.sum(dim=1, keepdim=True)
    row_sums[row_sums == 0] = 1
    return (weighted / row_sums).to_sparse().coalesce()


def model_settings(graph, configuration):
    return {
        "input_size": graph["features"].shape[1],
        "class_count": len(graph["classes"]),
        "hidden_size": configuration["hidden_size"],
        "depth": configuration["depth"],
        "dropout": configuration["dropout"],
    }


class Setting(setting):
    def __init__(self, output, smoke=False, resume=False):
        super().__init__("Stage 5", "Validation selection before test evaluation")
        self.output = output
        self.smoke = smoke
        self.resume = resume

    def train_run(self, graph, config_name, seed):
        run_path = self.output / graph["name"] / config_name / f"seed_{seed}"
        configuration = configurations(graph["name"])[config_name]
        settings = model_settings(graph, configuration)
        epochs = EPOCH_LIMITS[graph["name"]]
        if self.smoke:
            epochs = 2
        if self.resume and run_path.exists():
            for filename in ["record.json", "model.pt", "history.csv", "split.npz"]:
                if not (run_path / filename).is_file():
                    raise FileExistsError(f"Incomplete run: {run_path}; choose a fresh output path")
            record = json.loads((run_path / "record.json").read_text())
            if "test" in record:
                raise ValueError("Cannot resume training after test evaluation")
            if record["statistics"] != graph["statistics"] or record["model_settings"] != settings:
                raise ValueError("Saved data or model settings do not match")
            if record["configuration"] != config_name:
                raise ValueError("Saved configuration name does not match")
            weighting = "tfidf" if configuration.get("tfidf", False) else "row_normalized"
            if record["feature_weighting"] != weighting:
                raise ValueError("Saved feature weighting does not match")
            if record["seed"] != seed or record["max_epochs"] != epochs:
                raise ValueError("Saved seed or epoch limit does not match")
            if record["first_layer_l2"] != configuration.get("weight_decay", 0.0005):
                raise ValueError("Saved L2 coefficient does not match")
            print("Retained completed run:", graph["name"], config_name, seed, flush=True)
            return
        run_path.mkdir(parents=True, exist_ok=False)
        split = make_split(graph["labels"].numpy(), graph["name"], seed)
        np.savez_compressed(run_path / "split.npz", **split)
        torch.manual_seed(seed)
        model = Method_GCN(**settings)
        adjacency = model_inputs(graph, configuration)
        features = model_features(graph, configuration)
        weight_decay = configuration.get("weight_decay", 0.0005)
        patience = 30
        start = time.perf_counter()
        history, best_epoch = model.fit(
            features, adjacency, graph["labels"], split,
            epochs=epochs, patience=patience, weight_decay=weight_decay,
        )
        elapsed = time.perf_counter() - start
        record = {
            "dataset": graph["name"], "configuration": config_name,
            "seed": seed, "smoke": self.smoke,
            "model_settings": settings, "use_edges": configuration["use_edges"],
            "optimizer": "Adam", "learning_rate": 0.01,
            "first_layer_l2": weight_decay, "max_epochs": epochs, "patience": patience,
            "feature_weighting": "tfidf" if configuration.get("tfidf", False) else "row_normalized",
            "input_representation": "sparse_coo" if features.is_sparse else "dense",
            "checkpoint_rule": "minimum validation cross-entropy",
            "best_epoch": best_epoch, "epochs_run": len(history),
            "validation": history[best_epoch - 1], "training_seconds": elapsed,
            "split_sizes": {}, "statistics": graph["statistics"],
            "classes": graph["classes"], "threads": torch.get_num_threads(),
            "environment": {
                "python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "device": "cpu",
            },
        }
        for name, indices in split.items():
            record["split_sizes"][name] = len(indices)
        with (run_path / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        torch.save({"state_dict": model.state_dict(), "settings": settings}, run_path / "model.pt")
        write_json(run_path / "record.json", record)
        print(graph["name"], config_name, seed, "val", round(record["validation"]["val_accuracy"], 4),
              "epoch", best_epoch, "seconds", round(elapsed, 1), flush=True)

    def train_dataset(self, graph):
        config_names = list(configurations(graph["name"]))
        seeds = final_seeds(graph["name"])[:3]
        if self.smoke:
            config_names = ["baseline"]
            seeds = [final_seeds(graph["name"])[0]]
        for config_name in config_names:
            for seed in seeds:
                self.train_run(graph, config_name, seed)
        selection = self.select_configuration(graph["name"], config_names, seeds)
        if not self.smoke:
            for seed in final_seeds(graph["name"]):
                if seed not in seeds:
                    self.train_run(graph, selection["selected"], seed)

    def select_configuration(self, dataset_name, configurations, seeds):
        comparisons = []
        for config_name in configurations:
            accuracies = []
            losses = []
            for seed in seeds:
                path = self.output / dataset_name / config_name / f"seed_{seed}" / "record.json"
                record = json.loads(path.read_text())
                accuracies.append(record["validation"]["val_accuracy"])
                losses.append(record["validation"]["val_loss"])
            comparisons.append({
                "configuration": config_name,
                "mean_val_accuracy": float(np.mean(accuracies)),
                "mean_val_loss": float(np.mean(losses)),
            })
        candidates = []
        for row in comparisons:
            if row["configuration"] != "no_edges":
                candidates.append(row)
        candidates.sort(key=validation_order)
        selection = {
            "selected": candidates[0]["configuration"], "tuning_seeds": seeds,
            "rule": "highest mean validation accuracy; ties use lowest mean validation loss",
            "test_used_for_selection": False, "comparisons": comparisons,
        }
        write_json(self.output / dataset_name / "selection.json", selection)
        return selection

    def evaluate_dataset(self, graph):
        dataset_path = self.output / graph["name"]
        if (dataset_path / "summary.json").exists():
            raise FileExistsError("Test evaluation already completed; use the audit script to verify")
        selection = json.loads((dataset_path / "selection.json").read_text())
        results = []
        for path in sorted(dataset_path.glob("*/seed_*/record.json")):
            record = json.loads(path.read_text())
            if "test" in record:
                raise ValueError("This output contains an already evaluated test")
            run_path = path.parent
            checkpoint = torch.load(run_path / "model.pt", map_location="cpu", weights_only=True)
            model = Method_GCN(**checkpoint["settings"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            configuration = configurations(graph["name"])[record["configuration"]]
            adjacency = model_inputs(graph, configuration)
            features = model_features(graph, configuration)
            with np.load(run_path / "split.npz") as saved:
                test_indices = saved["test"].copy()
            with torch.no_grad():
                logits = model(features, adjacency)
                predicted = logits[test_indices].argmax(dim=1).numpy()
                true_labels = graph["labels"][test_indices].numpy()
                test_loss = F.cross_entropy(logits[test_indices], graph["labels"][test_indices]).item()
            metrics = Evaluate(len(graph["classes"])).score(true_labels, predicted)
            metrics["loss"] = test_loss
            record["test"] = metrics
            write_json(path, record)
            np.savez_compressed(run_path / "predictions.npz", node_row=test_indices,
                                node_id=graph["node_ids"][test_indices], true_y=true_labels, pred_y=predicted)
            if record["configuration"] == selection["selected"] and record["seed"] == final_seeds(graph["name"])[0]:
                with torch.no_grad():
                    embeddings = model.encode(features, adjacency).numpy()
                np.savez_compressed(run_path / "embeddings.npz", node_id=graph["node_ids"], embeddings=embeddings)
            results.append(record)
        summary = summarize(results, selection)
        write_json(dataset_path / "summary.json", summary)
        print(graph["name"], "selected", selection["selected"], "test mean", summary["final"]["accuracy"], flush=True)


def summarize(records, selection):
    selected = []
    for record in records:
        if record["configuration"] == selection["selected"]:
            selected.append(record)
    final = {"configuration": selection["selected"], "runs": len(selected), "seeds": []}
    for record in selected:
        final["seeds"].append(record["seed"])
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    for metric in metrics:
        values = []
        for record in selected:
            values.append(record["test"][metric])
        sample_sd = 0.0
        if len(values) > 1:
            sample_sd = float(np.std(values, ddof=1))
        final[metric] = {"mean": float(np.mean(values)), "sd": sample_sd,
                         "sem": sample_sd / math.sqrt(len(values))}
    ablations = []
    for comparison in selection["comparisons"]:
        config_name = comparison["configuration"]
        test_values = []
        for record in records:
            if record["configuration"] == config_name and record["seed"] in selection["tuning_seeds"]:
                test_values.append(record["test"]["accuracy"])
        row = dict(comparison)
        row["test_accuracy_mean"] = float(np.mean(test_values))
        row["runs"] = len(test_values)
        ablations.append(row)
    return {"final": final, "ablations": ablations, "test_used_for_selection": False}


def plot_learning_curves(output, dataset_names):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, len(dataset_names), figsize=(11, 5.6), squeeze=False, layout="constrained")
    for column, name in enumerate(dataset_names):
        selection = json.loads((output / name / "selection.json").read_text())
        seeds = selection.get("seeds", final_seeds(name))
        seed = seeds[0]
        path = output / name / selection["selected"] / f"seed_{seed}"
        record = json.loads((path / "record.json").read_text())
        with (path / "history.csv").open() as file:
            history = list(csv.DictReader(file))
        epochs = []
        for row in history:
            epochs.append(int(row["epoch"]))
        for row_index, metric in enumerate(["loss", "accuracy"]):
            train_values = []
            val_values = []
            for row in history:
                train_values.append(float(row["train_" + metric]))
                val_values.append(float(row["val_" + metric]))
            axis = axes[row_index, column]
            axis.plot(epochs, train_values, label="Training", color="#2166ac")
            axis.plot(epochs, val_values, label="Validation", color="#ba4d27")
            axis.axvline(record["best_epoch"], color="#666666", linestyle="--", alpha=0.7, label="Checkpoint")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Cross-entropy" if metric == "loss" else "Accuracy")
            axis.grid(alpha=0.2)
            if row_index == 0:
                axis.set_title(name.capitalize() + " / " + selection["selected"])
    axes[0, 0].legend(fontsize=8)
    plot_path = output
    if len(dataset_names) == 1:
        plot_path = output / dataset_names[0]
    figure.savefig(plot_path / "learning_curves.png", dpi=180)
    plt.close(figure)


def plot_embeddings(output, dataset_names):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from sklearn.decomposition import PCA

    figure, axes = plt.subplots(1, len(dataset_names), figsize=(11, 3.1), squeeze=False, layout="constrained")
    for column, name in enumerate(dataset_names):
        dataset_path = output / name
        selection = json.loads((dataset_path / "selection.json").read_text())
        seeds = selection.get("seeds", final_seeds(name))
        seed = seeds[0]
        path = dataset_path / selection["selected"] / f"seed_{seed}"
        record = json.loads((path / "record.json").read_text())
        with np.load(path / "embeddings.npz") as saved:
            coordinates = PCA(n_components=2, svd_solver="full").fit_transform(saved["embeddings"].astype(np.float64))
        # Labels color the finished plot only. PCA uses the learned vectors alone.
        with np.load(path / "predictions.npz") as saved:
            rows = saved["node_row"]
            true_labels = saved["true_y"]
        axis = axes[0, column]
        for class_index, class_name in enumerate(record["classes"]):
            class_rows = rows[true_labels == class_index]
            axis.scatter(coordinates[class_rows, 0], coordinates[class_rows, 1],
                         s=5, alpha=0.55, label=class_name)
        axis.set_title(name.capitalize())
        axis.set_xlabel("Principal component 1")
        axis.set_ylabel("Principal component 2")
    plot_path = output
    if len(dataset_names) == 1:
        plot_path = output / dataset_names[0]
    figure.savefig(plot_path / "embeddings.png", dpi=180)
    plt.close(figure)


def write_comparison(output):
    rows = []
    for name in DATASETS:
        path = output / name / "summary.json"
        if not path.exists():
            return
        summary = json.loads(path.read_text())
        final = summary["final"]
        row = {"dataset": name, "configuration": final["configuration"], "runs": final["runs"]}
        for metric in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            for statistic in ["mean", "sd", "sem"]:
                row[metric + "_" + statistic] = final[metric][statistic]
        rows.append(row)
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
