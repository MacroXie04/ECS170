"""Reproduce the fixed Citeseer result; no further architecture search."""

import csv
import hashlib
import json
import platform
import time

import numpy as np
import torch

from local_code.base_class.setting import setting
from .Evaluate import Evaluate
from .Method_APPNP import Method_APPNP
from .Setting import make_split, write_json

CONFIGURATION = "appnp64_l2"
SEEDS = list(range(1010, 1020))
TRAINING = {
    "epochs": 1000, "patience": 100, "learning_rate": 0.01,
    "weight_decay": 0.05, "checkpoint_metric": "accuracy", "balanced_validation": True,
}


def appnp_features(graph):
    # Normalize the original values directly to reproduce the saved experiment.
    features = graph["raw_features"]
    lengths = features.square().sum(dim=1, keepdim=True).sqrt()
    lengths[lengths == 0] = 1.0
    return (features / lengths).to_sparse().coalesce()


def appnp_split(labels, seed):
    split = make_split(labels, "citeseer", seed)
    reserved = np.zeros(len(labels), dtype=bool)
    reserved[split["train"]] = True
    reserved[split["test"]] = True
    split["val"] = np.flatnonzero(~reserved)
    return split


def appnp_settings(graph):
    return {
        "input_size": graph["features"].shape[1], "class_count": len(graph["classes"]),
        "hidden_size": 64, "dropout": 0.5, "input_dropout": 0.5, "bias": True,
        "propagation_steps": 10, "restart": 0.1,
    }


def appnp_record(graph, seed, history, best_epoch, seconds, smoke=False):
    split = appnp_split(graph["labels"].numpy(), seed)
    sizes = {}
    for name, rows in split.items():
        sizes[name] = len(rows)
    return {
        "dataset": "citeseer", "configuration": CONFIGURATION, "seed": seed,
        "smoke": smoke, "model_settings": appnp_settings(graph), "training": dict(TRAINING),
        "statistics": graph["statistics"], "classes": graph["classes"], "split_sizes": sizes,
        "best_epoch": best_epoch, "epochs_run": len(history), "validation": history[best_epoch - 1],
        "training_seconds": seconds, "feature_weighting": "L2 row normalization",
        "checkpoint_rule": "maximum macro validation accuracy; tie minimum macro cross-entropy",
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "device": "cpu", "threads": torch.get_num_threads()},
    }


class Setting_APPNP(setting):
    def __init__(self, output, smoke=False, resume=False):
        super().__init__("Stage 5 Citeseer", "Fixed APPNP reproduction")
        self.output = output
        self.smoke = smoke
        self.resume = resume

    def train_dataset(self, graph):
        path = self.output / "citeseer"
        path.mkdir(parents=True, exist_ok=True)
        seeds = SEEDS
        if self.smoke:
            seeds = SEEDS[:1]
        selection = {
            "selected": CONFIGURATION, "seeds": seeds,
            "configuration_fixed_before_this_evaluation": True,
            "historical_family_selection_used_test_results": True,
            "scope": "Fixed-configuration reproduction; historical exploratory tests are in experiment_history.json",
        }
        selection_path = path / "selection.json"
        if selection_path.exists():
            if json.loads(selection_path.read_text()) != selection:
                raise ValueError("Existing selection differs; choose a fresh output path")
        else:
            write_json(selection_path, selection)
        features = appnp_features(graph)
        for seed in seeds:
            run_path = path / CONFIGURATION / f"seed_{seed}"
            if self.resume and (run_path / "record.json").exists():
                record = json.loads((run_path / "record.json").read_text())
                if "test" in record:
                    raise ValueError("Cannot resume training after test evaluation")
                if record["statistics"] != graph["statistics"] or record["model_settings"] != appnp_settings(graph):
                    raise ValueError("Saved data or settings differ")
                expected_training = dict(TRAINING)
                if self.smoke:
                    expected_training["epochs"] = 2
                if record["training"] != expected_training or record["smoke"] != self.smoke:
                    raise ValueError("Saved training protocol differs")
                for filename in ["model.pt", "history.csv", "split.npz"]:
                    if not (run_path / filename).exists():
                        raise FileNotFoundError(run_path / filename)
                continue
            run_path.mkdir(parents=True, exist_ok=False)
            split = appnp_split(graph["labels"].numpy(), seed)
            torch.manual_seed(seed)
            model = Method_APPNP(**appnp_settings(graph))
            training = dict(TRAINING)
            if self.smoke:
                training["epochs"] = 2
            start = time.perf_counter()
            history, best_epoch = model.fit(features, graph["adjacency"], graph["labels"], split, **training)
            seconds = time.perf_counter() - start
            record = appnp_record(graph, seed, history, best_epoch, seconds, self.smoke)
            record["training"] = training
            np.savez_compressed(run_path / "split.npz", **split)
            with (run_path / "history.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(history[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(history)
            torch.save({"settings": appnp_settings(graph), "state_dict": model.state_dict()}, run_path / "model.pt")
            write_json(run_path / "record.json", record)
            print("citeseer", seed, "validation", record["validation"]["val_accuracy"], flush=True)

    def evaluate_dataset(self, graph):
        path = self.output / "citeseer"
        selection = json.loads((path / "selection.json").read_text())
        seeds = selection["seeds"]
        lock = {"selection_sha256": hashlib.sha256((path / "selection.json").read_bytes()).hexdigest(),
                "source_sha256": graph["statistics"]["source_sha256"], "checkpoints": {}}
        for seed in seeds:
            checkpoint_path = path / CONFIGURATION / f"seed_{seed}" / "model.pt"
            lock["checkpoints"][str(seed)] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        lock_path = path / "test_lock.json"
        if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
            raise ValueError("The test selection or checkpoints changed")
        write_json(lock_path, lock)
        features = appnp_features(graph)
        records = []
        for seed in seeds:
            run_path = path / CONFIGURATION / f"seed_{seed}"
            record = json.loads((run_path / "record.json").read_text())
            checkpoint = torch.load(run_path / "model.pt", weights_only=True)
            model = Method_APPNP(**checkpoint["settings"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            split = appnp_split(graph["labels"].numpy(), seed)
            with torch.no_grad():
                logits = model(features, graph["adjacency"])[split["test"]]
                probabilities = torch.softmax(logits.double(), dim=1).numpy()
            predicted = probabilities.argmax(axis=1)
            truth = graph["labels"][split["test"]].numpy()
            record["test"] = Evaluate(len(graph["classes"])).score(truth, predicted)
            np.savez_compressed(run_path / "predictions.npz", node_row=split["test"],
                                node_id=graph["node_ids"][split["test"]], true_y=truth,
                                pred_y=predicted, probabilities=probabilities)
            if seed == seeds[0]:
                with torch.no_grad():
                    embeddings = model.node_embeddings(features, graph["adjacency"]).numpy()
                np.savez_compressed(run_path / "embeddings.npz", embeddings=embeddings, node_id=graph["node_ids"])
            write_json(run_path / "record.json", record)
            records.append(record)
        final = {"configuration": CONFIGURATION, "runs": len(seeds), "seeds": seeds}
        for metric in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            values = []
            for record in records:
                values.append(record["test"][metric])
            deviation = 0.0
            if len(values) > 1:
                deviation = float(np.std(values, ddof=1))
            final[metric] = {"mean": float(np.mean(values)), "sd": deviation,
                             "sem": deviation / np.sqrt(len(values))}
        write_json(path / "summary.json", {"final": final, "ablations": [],
                    "selection_note": "Retained after exploratory comparisons at the user's request; not a fresh confirmatory benchmark"})
        print("citeseer final", final["accuracy"], flush=True)
