#!/usr/bin/env python3
"""Run a hyperparameter sweep over the regularization parameter C.

Extracts features once and evaluates multiple C values to find the
optimal regularization strength for the linear probe classifier.

Usage:
    python scripts/sweep.py
    python scripts/sweep.py --model ViT-B/32 --C-values 0.01 0.1 0.316 1.0 10.0
    python scripts/sweep.py --help
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_dataset
from src.evaluation import evaluate_classifier, train_classifier
from src.features import extract_features, load_clip_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="CLIP model name (e.g., ViT-B/32). Overrides config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Compute device. Overrides config.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name (e.g., cifar100). Overrides config.",
    )
    parser.add_argument(
        "--C-values",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 0.316, 1.0, 3.16, 10.0, 100.0],
        help="List of C values to sweep over.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to save sweep results.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the hyperparameter sweep."""
    args = parse_args()

    # Load config
    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_path.exists():
            config_path = str(default_path)

    if config_path:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "model": {"name": "ViT-B/32", "device": "auto"},
            "dataset": {"name": "cifar100", "root": "~/.cache", "batch_size": 100, "num_workers": 2},
            "classifier": {"max_iter": 1000, "random_state": 0, "solver": "lbfgs"},
        }

    if args.model is not None:
        config["model"]["name"] = args.model
    if args.device is not None:
        config["model"]["device"] = args.device
    if args.dataset is not None:
        config["dataset"]["name"] = args.dataset

    logger.info("=" * 60)
    logger.info("CLIP Linear Probe - Hyperparameter Sweep")
    logger.info("=" * 60)
    logger.info("Model: %s", config["model"]["name"])
    logger.info("Dataset: %s", config["dataset"]["name"])
    logger.info("C values: %s", args.C_values)
    logger.info("=" * 60)

    # Load model and dataset
    model, preprocess, device = load_clip_model(
        model_name=config["model"]["name"],
        device=config["model"]["device"],
    )

    train_loader, test_loader, num_classes = load_dataset(
        name=config["dataset"]["name"],
        root=config["dataset"]["root"],
        preprocess=preprocess,
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"].get("num_workers", 2),
    )

    # Extract features once
    normalize = config.get("features", {}).get("normalize", True)

    logger.info("Extracting training features...")
    train_features, train_labels = extract_features(
        model, train_loader, device, normalize=normalize
    )

    logger.info("Extracting test features...")
    test_features, test_labels = extract_features(
        model, test_loader, device, normalize=normalize
    )

    # Sweep over C values
    sweep_results = []
    best_accuracy = 0.0
    best_C = None

    for C in args.C_values:
        logger.info("-" * 40)
        logger.info("Evaluating C = %.4f", C)

        classifier = train_classifier(
            train_features=train_features,
            train_labels=train_labels,
            C=C,
            max_iter=config["classifier"]["max_iter"],
            random_state=config["classifier"]["random_state"],
            solver=config["classifier"].get("solver", "lbfgs"),
        )

        results = evaluate_classifier(
            classifier=classifier,
            test_features=test_features,
            test_labels=test_labels,
        )

        sweep_results.append({"C": C, **results})

        if results["accuracy"] > best_accuracy:
            best_accuracy = results["accuracy"]
            best_C = C

    # Save sweep results
    os.makedirs(args.results_dir, exist_ok=True)
    model_tag = config["model"]["name"].replace("/", "-")
    dataset_tag = config["dataset"]["name"]
    filepath = os.path.join(
        args.results_dir, f"sweep_{model_tag}_{dataset_tag}.json"
    )

    output = {
        "config": config,
        "C_values": args.C_values,
        "results": sweep_results,
        "best_C": best_C,
        "best_accuracy": best_accuracy,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print()
    print("=" * 60)
    print("  Sweep Results")
    print("=" * 60)
    print(f"  {'C':>10}  {'Accuracy':>10}")
    print(f"  {'-'*10}  {'-'*10}")
    for r in sweep_results:
        marker = " <-- best" if r["C"] == best_C else ""
        print(f"  {r['C']:>10.4f}  {r['accuracy']:>9.3f}%{marker}")
    print("=" * 60)
    print(f"  Best C = {best_C}, Accuracy = {best_accuracy:.3f}%")
    print(f"  Results saved to: {filepath}")
    print("=" * 60)


if __name__ == "__main__":
    main()
