"""Run from the repository root or directly from this script's directory."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Setting_APPNP import Setting_APPNP
from local_code.stage_5_code.Setting import DATASETS, Setting, plot_embeddings, plot_learning_curves, write_comparison


def main():
    parser = argparse.ArgumentParser(description="Stage 5: custom PyTorch GCN")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "stage_5_data")
    parser.add_argument("--output", type=Path, default=ROOT / "result" / "stage_5_result")
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    parser.add_argument("--phase", choices=["train", "evaluate", "all", "plot"], default="all")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Two epochs, one seed; use a fresh output path")
    parser.add_argument("--resume", action="store_true", help="Retain completed training runs after checking data and settings")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    dataset_names = DATASETS
    if args.dataset != "all":
        dataset_names = [args.dataset]
    runner = Setting(args.output, args.smoke, args.resume)
    for name in dataset_names:
        if args.phase == "plot":
            continue
        graph = Dataset_Loader(args.data, name).load()
        dataset_runner = runner
        if name == "citeseer":
            baseline_runner = Setting(args.output / "baselines", args.smoke, args.resume)
            if args.phase in ["train", "all"]:
                baseline_runner.train_dataset(graph)
            if args.phase in ["evaluate", "all"]:
                baseline_runner.evaluate_dataset(graph)
            dataset_runner = Setting_APPNP(args.output, args.smoke, args.resume)
        if args.phase in ["train", "all"]:
            dataset_runner.train_dataset(graph)
        if args.phase in ["evaluate", "all"]:
            dataset_runner.evaluate_dataset(graph)
    plot_learning_curves(args.output, dataset_names)
    if args.phase in ["evaluate", "all", "plot"]:
        plot_embeddings(args.output, dataset_names)
        write_comparison(args.output)


if __name__ == "__main__":
    main()
