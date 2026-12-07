"""Reproducible GCN experiments for the three Stage 5 citation networks.

The course dataset has one graph per network. Labels are used only to select
disjoint, class-balanced training, validation, and test nodes. Message passing
may use the entire graph, as in the supplied transductive dataset loader.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


SPLIT_SIZES = {
    "cora": {"train": 20, "test": 150},
    "citeseer": {"train": 20, "test": 200},
    "pubmed": {"train": 20, "test": 200},
}


@dataclass
class GraphData:
    name: str
    features: np.ndarray
    labels: np.ndarray
    class_names: list[str]
    adjacency: torch.Tensor
    raw_directed_edges: int
    undirected_edges: int


def load_graph(data_zip: Path, name: str) -> GraphData:
    """Read the instructor's node/link files without extracting the ZIP."""
    if name not in SPLIT_SIZES:
        raise ValueError(f"Unknown dataset: {name}")
    node_name = f"stage_5_data/{name}/node"
    link_name = f"stage_5_data/{name}/link"
    node_ids: list[str] = []
    feature_rows: list[np.ndarray] = []
    label_names: list[str] = []
    with zipfile.ZipFile(data_zip) as archive:
        with archive.open(node_name) as nodes:
            for line_number, raw_line in enumerate(nodes, start=1):
                parts = raw_line.decode("utf-8").split()
                if not parts:
                    continue
                if len(parts) < 3:
                    raise ValueError(f"Malformed {name}/node line {line_number}")
                node_ids.append(parts[0])
                feature_rows.append(
                    np.fromiter((float(value) for value in parts[1:-1]), dtype=np.float32)
                )
                label_names.append(parts[-1])

        node_to_row = {node_id: row for row, node_id in enumerate(node_ids)}
        if len(node_to_row) != len(node_ids):
            raise ValueError(f"Duplicate node ID in {name}/node")
        sources: list[int] = []
        targets: list[int] = []
        with archive.open(link_name) as links:
            for line_number, raw_line in enumerate(links, start=1):
                parts = raw_line.decode("utf-8").split()
                if not parts:
                    continue
                if len(parts) != 2:
                    raise ValueError(f"Malformed {name}/link line {line_number}")
                try:
                    sources.append(node_to_row[parts[0]])
                    targets.append(node_to_row[parts[1]])
                except KeyError as exc:
                    raise ValueError(
                        f"Unknown node ID on {name}/link line {line_number}: {exc}"
                    ) from exc

    features = np.stack(feature_rows).astype(np.float32, copy=False)
    class_names = sorted(set(label_names))
    class_to_index = {label: index for index, label in enumerate(class_names)}
    labels = np.asarray([class_to_index[label] for label in label_names], dtype=np.int64)
    node_count = len(node_ids)

    # Match the supplied loader: use the pointwise maximum of A and A.T, add
    # an identity matrix, then calculate D^-1/2 (A + I) D^-1/2. Existing
    # self-links remain, so they have diagonal weight 2 after adding I.
    sources_array = np.asarray(sources, dtype=np.int64)
    targets_array = np.asarray(targets, dtype=np.int64)
    directed = sp.coo_matrix(
        (
            np.ones(len(sources), dtype=np.float32),
            (sources_array, targets_array),
        ),
        shape=(node_count, node_count),
        dtype=np.float32,
    ).tocsr()
    undirected = directed.maximum(directed.T)
    undirected_edges = int(sp.triu(undirected, k=1).nnz)
    with_self_loops = undirected + sp.eye(
        node_count, dtype=np.float32, format="csr"
    )
    degrees = np.asarray(with_self_loops.sum(axis=1)).ravel()
    inverse_sqrt = np.power(degrees, -0.5, dtype=np.float32)
    normalized = (
        sp.diags(inverse_sqrt) @ with_self_loops @ sp.diags(inverse_sqrt)
    ).tocoo()
    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(np.stack((normalized.row, normalized.col)).astype(np.int64)),
        torch.from_numpy(normalized.data.astype(np.float32)),
        (node_count, node_count),
        dtype=torch.float32,
        check_invariants=True,
    ).coalesce()
    return GraphData(
        name=name,
        features=features,
        labels=labels,
        class_names=class_names,
        adjacency=adjacency,
        raw_directed_edges=len(sources),
        undirected_edges=undirected_edges,
    )


def stratified_split(
    labels: np.ndarray,
    class_count: int,
    train_per_class: int,
    val_per_class: int,
    test_per_class: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Sample distinct nodes of each class before any training begins."""
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    required = train_per_class + val_per_class + test_per_class
    for label in range(class_count):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < required:
            raise ValueError(
                f"Class {label} has {len(candidates)} nodes; {required} are needed"
            )
        shuffled = rng.permutation(candidates)
        train_parts.append(shuffled[:train_per_class])
        val_parts.append(shuffled[train_per_class : train_per_class + val_per_class])
        test_parts.append(shuffled[train_per_class + val_per_class : required])
    split = {
        "train": rng.permutation(np.concatenate(train_parts)).astype(np.int64),
        "val": rng.permutation(np.concatenate(val_parts)).astype(np.int64),
        "test": rng.permutation(np.concatenate(test_parts)).astype(np.int64),
    }
    all_selected = np.concatenate(tuple(split.values()))
    if len(np.unique(all_selected)) != len(all_selected):
        raise AssertionError("Train, validation, and test nodes must be disjoint")
    return split


class GraphOperator:
    """Multiply by normalized adjacency on CPU/CUDA or aggregate on MPS."""

    def __init__(self, adjacency: torch.Tensor, device: torch.device):
        self.device = device
        if device.type == "mps":
            # MPS sparse matrix multiplication is not available in all PyTorch
            # builds. Weighted index_add implements the same sparse operation.
            self.adjacency = None
            self.rows = adjacency.indices()[0].to(device)
            self.columns = adjacency.indices()[1].to(device)
            self.weights = adjacency.values().to(device)
            self.node_count = adjacency.shape[0]
        else:
            self.adjacency = adjacency.to(device)
            self.rows = self.columns = self.weights = None
            self.node_count = adjacency.shape[0]

    def matmul(self, support: torch.Tensor) -> torch.Tensor:
        if self.adjacency is not None:
            return torch.sparse.mm(self.adjacency, support)
        output = support.new_zeros((self.node_count, support.shape[1]))
        output.index_add_(
            0,
            self.rows,
            support.index_select(0, self.columns) * self.weights.unsqueeze(1),
        )
        return output


class GraphConvolution(nn.Module):
    def __init__(self, input_features: int, output_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_features, output_features))
        self.bias = nn.Parameter(torch.zeros(output_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, graph: GraphOperator) -> torch.Tensor:
        return graph.matmul(x @ self.weight) + self.bias


class GCN(nn.Module):
    def __init__(
        self, input_features: int, output_classes: int, hidden_dims: list[int], dropout: float
    ):
        super().__init__()
        dimensions = [input_features, *hidden_dims, output_classes]
        self.layers = nn.ModuleList(
            GraphConvolution(before, after)
            for before, after in zip(dimensions[:-1], dimensions[1:])
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, graph: GraphOperator) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = layer(x, graph)
            if index < len(self.layers) - 1:
                x = F.relu(x)
        return x


def classification_metrics(
    truth: np.ndarray, predicted: np.ndarray, class_names: list[str]
) -> dict[str, object]:
    class_count = len(class_names)
    confusion = np.bincount(
        truth.astype(np.int64) * class_count + predicted.astype(np.int64),
        minlength=class_count * class_count,
    ).reshape(class_count, class_count)
    true_positive = np.diag(confusion).astype(np.float64)
    predicted_total = confusion.sum(axis=0)
    actual_total = confusion.sum(axis=1)
    precision = np.divide(
        true_positive,
        predicted_total,
        out=np.zeros(class_count, dtype=np.float64),
        where=predicted_total != 0,
    )
    recall = np.divide(
        true_positive,
        actual_total,
        out=np.zeros(class_count, dtype=np.float64),
        where=actual_total != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(class_count, dtype=np.float64),
        where=precision + recall != 0,
    )
    return {
        "accuracy": float(true_positive.sum() / len(truth)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(actual_total[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": confusion.tolist(),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(
    graph_data: GraphData,
    split: dict[str, np.ndarray],
    graph_operator: GraphOperator,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    hidden_dims: list[int],
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    seed: int,
) -> dict[str, object]:
    set_seed(seed)
    device = features.device
    indices = {key: torch.from_numpy(value).to(device) for key, value in split.items()}
    model = GCN(
        features.shape[1], len(graph_data.class_names), hidden_dims, dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features, graph_operator)
        loss = F.cross_entropy(logits[indices["train"]], labels[indices["train"]])
        loss.backward()
        optimizer.step()

        train_losses.append(float(loss.detach().item()))
        model.eval()
        with torch.no_grad():
            val_logits = model(features, graph_operator)[indices["val"]]
            val_loss = F.cross_entropy(val_logits, labels[indices["val"]])
        val_value = float(val_loss.item())
        val_losses.append(val_value)
        if val_value < best_val_loss - 1e-8:
            best_val_loss = val_value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training produced no validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_predictions = model(features, graph_operator).argmax(dim=1)

    def metrics_for(key: str) -> dict[str, object]:
        selected = indices[key]
        return classification_metrics(
            labels[selected].cpu().numpy(),
            all_predictions[selected].cpu().numpy(),
            graph_data.class_names,
        )

    return {
        "model": {
            "name": "GCN",
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "layer_count": len(hidden_dims) + 1,
            "initialization": "Xavier uniform weights, zero biases",
        },
        "training": {
            "seed": seed,
            "epochs_requested": epochs,
            "epochs_ran": len(train_losses),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "patience": patience,
            "optimizer": "Adam",
            "loss": "cross entropy on training nodes",
            "duration_seconds": time.perf_counter() - started,
        },
        "history": {"train_loss": train_losses, "val_loss": val_losses},
        "train_metrics": metrics_for("train"),
        "val_metrics": metrics_for("val"),
        "test_metrics": metrics_for("test"),
    }


def save_loss_plot(run: dict[str, object], path: Path, title: str) -> None:
    cache_dir = Path(tempfile.gettempdir()) / "ecs170_stage5_plot_cache"
    (cache_dir / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    history = run["history"]
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(figsize=(6, 3.5), dpi=170)
    axes.plot(epochs, history["train_loss"], label="Training loss", linewidth=1.7)
    axes.plot(epochs, history["val_loss"], label="Validation loss", linewidth=1.4)
    axes.axvline(run["training"]["best_epoch"], color="gray", linestyle=":", linewidth=1)
    axes.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=title)
    axes.grid(alpha=0.2)
    axes.legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def save_json(path: Path, results: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def select_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return torch.device(name)


def build_parser() -> argparse.ArgumentParser:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-zip",
        type=Path,
        default=repository.parent / "Project" / "Datasets" / "stage_5_data.zip",
    )
    parser.add_argument("--output-dir", type=Path, default=repository / "result" / "stage_5_result")
    parser.add_argument(
        "--datasets", nargs="+", choices=list(SPLIT_SIZES), default=list(SPLIT_SIZES)
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=170)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.patience < 1 or args.hidden_dim < 1:
        raise ValueError("epochs, patience, and hidden-dim must be positive")
    if not 0 <= args.dropout < 1:
        raise ValueError("dropout must lie in [0, 1)")
    if args.val_per_class < 1:
        raise ValueError("val-per-class must be positive for checkpoint selection")
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    device = select_device(args.device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_zip = args.data_zip.resolve()
    if not data_zip.is_file():
        raise FileNotFoundError(data_zip)

    results: dict[str, object] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "seed": args.seed,
        "data_source": data_zip.name,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
            "scikit_learn": package_version("scikit-learn"),
            "matplotlib": package_version("matplotlib"),
        },
        "feature_preprocessing": "raw float32 features, as in supplied dataset loader",
        "adjacency_preprocessing": "symmetrize links, add self-loops, D^-1/2 A D^-1/2",
        "comparison": {
            "baseline": "two graph-convolution layers, one hidden layer",
            "deeper": "three graph-convolution layers, two hidden layers",
            "changed_parameter": "depth; hidden width and all other settings fixed",
        },
        "datasets": {},
    }
    result_path = output_dir / "experiment_results.json"
    for name in args.datasets:
        print(f"Loading {name} from {data_zip}", flush=True)
        graph_data = load_graph(data_zip, name)
        dataset_offset = list(SPLIT_SIZES).index(name)
        split_seed = args.seed + dataset_offset
        required = SPLIT_SIZES[name]
        split = stratified_split(
            graph_data.labels,
            len(graph_data.class_names),
            required["train"],
            args.val_per_class,
            required["test"],
            split_seed,
        )
        split_path = output_dir / "splits" / f"{name}_seed{split_seed}.npz"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(split_path, **split)
        dataset_results = {
            "n_nodes": int(graph_data.features.shape[0]),
            "n_edges": graph_data.raw_directed_edges,
            "n_undirected_edges": graph_data.undirected_edges,
            "n_features": int(graph_data.features.shape[1]),
            "n_classes": len(graph_data.class_names),
            "class_names": graph_data.class_names,
            "split": {
                "seed": split_seed,
                "train_per_class": required["train"],
                "val_per_class": args.val_per_class,
                "test_per_class": required["test"],
                "train_count": len(split["train"]),
                "val_count": len(split["val"]),
                "test_count": len(split["test"]),
                "indices_path": str(split_path.relative_to(output_dir)),
            },
            "runs": {},
        }
        results["datasets"][name] = dataset_results
        features = torch.from_numpy(graph_data.features).to(device)
        labels = torch.from_numpy(graph_data.labels).to(device)
        graph_operator = GraphOperator(graph_data.adjacency, device)
        configurations = {
            "baseline": [args.hidden_dim],
            "deeper": [args.hidden_dim, args.hidden_dim],
        }
        for configuration_name, hidden_dims in configurations.items():
            print(f"Training {name} / {configuration_name}", flush=True)
            run = train_one(
                graph_data,
                split,
                graph_operator,
                features,
                labels,
                hidden_dims=hidden_dims,
                dropout=args.dropout,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                epochs=args.epochs,
                patience=args.patience,
                seed=args.seed + dataset_offset * 100,
            )
            plot_relative = Path("plots") / f"{name}_{configuration_name}_loss.png"
            save_loss_plot(run, output_dir / plot_relative, f"{name.title()} {configuration_name} GCN")
            run["plots"] = {"loss": str(plot_relative)}
            dataset_results["runs"][configuration_name] = run
            save_json(result_path, results)
            metrics = run["test_metrics"]
            print(
                f"{name} / {configuration_name}: "
                f"accuracy={metrics['accuracy']:.4f}, macro F1={metrics['f1_macro']:.4f}, "
                f"best epoch={run['training']['best_epoch']}",
                flush=True,
            )
    print(f"Saved {result_path}", flush=True)


if __name__ == "__main__":
    main()
