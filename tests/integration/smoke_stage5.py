"""Exercise Stage 5 GCN pipelines on small synthetic citation graphs.

Hongzhe, Xiaoyu, and Aileen each run in a separate process. Archived snapshots
are not used as writable output directories. Zizheng's Stage 5 unit tests run
from the integration workflow and are not repeated here.

Usage: python tests/integration/smoke_stage5.py [--member hongzhe|xiaoyu|aileen]
These short runs validate integration, not benchmark accuracy.
"""
import argparse
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import zipfile


REPO = Path(__file__).resolve().parents[2]
MEMBERS = ("hongzhe", "xiaoyu", "aileen")


def write_graph(folder, class_count, per_class, feature_count):
    folder.mkdir(parents=True, exist_ok=True)
    node_lines = []
    node_ids = []
    node_id = 0
    for label in range(class_count):
        for index in range(per_class):
            features = [f"{((index + 1) * (feature + 1) % 7) / 10 + 0.1:.1f}"
                        for feature in range(feature_count)]
            node_lines.append(" ".join([str(node_id), *features, str(label)]))
            node_ids.append(node_id)
            node_id += 1
    links = [f"{node_ids[index]} {node_ids[index + 1]}" for index in range(len(node_ids) - 1)]
    links.append(f"{node_ids[0]} {node_ids[len(node_ids) // 2]}")
    (folder / "node").write_text("\n".join(node_lines) + "\n", encoding="utf-8")
    (folder / "link").write_text("\n".join(links) + "\n", encoding="utf-8")
    return len(node_ids)


def finite_unit_interval(value, label):
    number = float(value)
    assert math.isfinite(number) and 0 <= number <= 1, (label, value)
    return number


def smoke_hongzhe(runtime):
    from local_code.stage_5_code.experiment import main

    runtime = Path(runtime)
    graph = runtime / "graph" / "cora"
    per_class = 180
    write_graph(graph, 2, per_class, 4)
    archive_path = runtime / "stage_5_data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(graph / "node", "stage_5_data/cora/node")
        archive.write(graph / "link", "stage_5_data/cora/link")
    output = runtime / "result"
    main(["--data-zip", str(archive_path), "--output-dir", str(output),
          "--datasets", "cora", "--device", "cpu", "--epochs", "2",
          "--patience", "1", "--hidden-dim", "4", "--val-per-class", "10",
          "--torch-threads", "2"])
    saved = json.loads((output / "experiment_results.json").read_text())
    dataset = saved["datasets"]["cora"]
    assert dataset["n_nodes"] == per_class * 2, dataset["n_nodes"]
    assert dataset["split"]["train_count"] == 40, dataset["split"]
    assert dataset["split"]["test_count"] == 300, dataset["split"]
    assert (output / "splits" / "cora_seed170.npz").is_file()
    for name in ("baseline", "deeper"):
        run = dataset["runs"][name]
        finite_unit_interval(run["test_metrics"]["accuracy"], name)
        finite_unit_interval(run["test_metrics"]["f1_macro"], name)
        assert run["training"]["epochs_ran"] >= 1, name
        assert (output / run["plots"]["loss"]).is_file(), name
        print(f"PASS hongzhe cora/{name}: synthetic training, metrics, split, loss plot",
              flush=True)


def smoke_xiaoyu(runtime):
    from script_gcn import run_experiment

    runtime = Path(runtime)
    per_class = 180
    write_graph(runtime / "data" / "stage_5_data" / "cora", 2, per_class, 4)
    scores = run_experiment("cora", hidden_dims=(4,), epochs=1, patience=1,
                            seed=170, name="integration_smoke")
    finite_unit_interval(scores["accuracy"], "xiaoyu accuracy")
    finite_unit_interval(scores["f1_macro"], "xiaoyu f1")
    output = runtime / "result" / "stage_5_result" / "cora" / "integration_smoke"
    config = json.loads((output / "run_config.json").read_text())
    assert config["train_count"] == 40, config["train_count"]
    assert config["test_count"] == 300, config["test_count"]
    assert config["node_count"] == per_class * 2, config["node_count"]
    with (output / "predictions.pkl").open("rb") as stream:
        saved = pickle.load(stream)
    assert len(saved["true_y"]) == len(saved["pred_y"]) == 300
    assert (output / "training_history.csv").is_file()
    assert (output / "gcn_weights.pt").is_file()
    assert (output / "learning_curve.png").is_file()
    print("PASS xiaoyu cora: synthetic training, metrics, predictions, checkpoint", flush=True)


def smoke_aileen(runtime):
    from stage5_common import run_gcn

    runtime = Path(runtime)
    write_graph(runtime / "data" / "stage_5_data" / "cora", 2, 6, 4)
    scores, model = run_gcn(
        "cora", seed=2, loader_options={"train_per_class": 2, "test_per_class": 2, "num_val": 2},
        hidden_size=4, max_epoch=1, verbose=False,
    )
    finite_unit_interval(scores["accuracy"], "aileen accuracy")
    assert len(model.loss_history) == 1 and math.isfinite(model.loss_history[0])
    saved_path = runtime / "result" / "stage_5_result" / "GCN_cora_prediction_result_2"
    with saved_path.open("rb") as stream:
        saved = pickle.load(stream)
    assert len(saved["true_y"]) == len(saved["pred_y"]) == 4
    print("PASS aileen cora: synthetic training, metrics, saved predictions", flush=True)


def worker(member, runtime):
    import torch

    runtime = Path(runtime).resolve()
    torch.set_num_threads(2)
    if member == "hongzhe":
        sys.path.insert(0, str(REPO / "implementations" / "hongzhe" / "stage5"))
        smoke_hongzhe(runtime)
        return
    source = REPO / "implementations" / member / "stage5"
    for name in ("local_code", "script"):
        shutil.copytree(source / name, runtime / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(runtime / "script" / "stage_5_script"))
    os.chdir(runtime)
    {"xiaoyu": smoke_xiaoyu, "aileen": smoke_aileen}[member](runtime)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", choices=(*MEMBERS, "all"), default="all")
    args = parser.parse_args(argv)
    selected = MEMBERS if args.member == "all" else (args.member,)
    for member in selected:
        with tempfile.TemporaryDirectory(prefix=f"ecs170-stage5-{member}-") as folder:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", DEVICE="cpu")
            env.pop("PYTHONPATH", None)
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--worker", member, folder], cwd=folder, env=env, check=True)
    print(f"PASS: {len(selected)} isolated Stage 5 synthetic smoke runs")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker" and sys.argv[2] in MEMBERS:
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
