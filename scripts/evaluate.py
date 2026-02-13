#!/usr/bin/env python3
"""Run CLIP linear probe evaluation.

Extracts image features from a labeled dataset using a frozen CLIP vision
encoder and trains a logistic regression classifier to evaluate the quality
of the learned representations.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --model ViT-L/14 --dataset cifar100 --C 0.316
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_dataset
from src.evaluation import evaluate_classifier, train_classifier
from src.features import extract_features, load_clip_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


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
        help="CLIP model name (e.g., ViT-B/32, ViT-L/14). Overrides config.",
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
        "--dataset-root",
        type=str,
        default=None,
        help="Dataset download/cache directory. Overrides config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for feature extraction. Overrides config.",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=None,
        help="Inverse regularization strength for logistic regression. Overrides config.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Maximum solver iterations. Overrides config.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory to save results. Overrides config.",
    )

    return parser.parse_args()


def merge_config(config: dict, args: argparse.Namespace) -> dict:
    """Merge CLI arguments into the configuration, with CLI taking priority.

    Args:
        config: Base configuration from YAML file.
        args: Parsed command-line arguments.

    Returns:
        Merged configuration dictionary.
    """
    if args.model is not None:
        config["model"]["name"] = args.model
    if args.device is not None:
        config["model"]["device"] = args.device
    if args.dataset is not None:
        config["dataset"]["name"] = args.dataset
    if args.dataset_root is not None:
        config["dataset"]["root"] = args.dataset_root
    if args.batch_size is not None:
        config["dataset"]["batch_size"] = args.batch_size
    if args.C is not None:
        config["classifier"]["C"] = args.C
    if args.max_iter is not None:
        config["classifier"]["max_iter"] = args.max_iter
    if args.results_dir is not None:
        config["output"]["results_dir"] = args.results_dir

    return config


def save_results(results: dict, results_dir: str, config: dict) -> str:
    """Save evaluation results to a JSON file.

    Args:
        results: Evaluation metrics dictionary.
        results_dir: Directory to save results.
        config: Configuration used for this run.

    Returns:
        Path to the saved results file.
    """
    os.makedirs(results_dir, exist_ok=True)

    model_name = config["model"]["name"].replace("/", "-")
    dataset_name = config["dataset"]["name"]
    filename = f"results_{model_name}_{dataset_name}.json"
    filepath = os.path.join(results_dir, filename)

    output = {
        "config": config,
        "results": results,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Results saved to: %s", filepath)
    return filepath


def main() -> None:
    """Run the full linear probe evaluation pipeline."""
    args = parse_args()

    # Load configuration
    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_path.exists():
            config_path = str(default_path)
        else:
            logger.error("No config file found. Use --config to specify one.")
            sys.exit(1)

    config = load_config(config_path)
    config = merge_config(config, args)

    logger.info("=" * 60)
    logger.info("CLIP Linear Probe Evaluation")
    logger.info("=" * 60)
    logger.info("Model: %s", config["model"]["name"])
    logger.info("Dataset: %s", config["dataset"]["name"])
    logger.info("Device: %s", config["model"]["device"])
    logger.info("Classifier C: %s", config["classifier"]["C"])
    logger.info("=" * 60)

    # Step 1: Load CLIP model
    model, preprocess, device = load_clip_model(
        model_name=config["model"]["name"],
        device=config["model"]["device"],
    )

    # Step 2: Load dataset
    train_loader, test_loader, num_classes = load_dataset(
        name=config["dataset"]["name"],
        root=config["dataset"]["root"],
        preprocess=preprocess,
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"].get("num_workers", 2),
    )

    # Step 3: Extract features
    normalize = config.get("features", {}).get("normalize", True)

    logger.info("Extracting training features...")
    train_features, train_labels = extract_features(
        model, train_loader, device, normalize=normalize
    )

    logger.info("Extracting test features...")
    test_features, test_labels = extract_features(
        model, test_loader, device, normalize=normalize
    )

    # Optional: cache features
    cache_dir = config.get("features", {}).get("cache_dir", "")
    if cache_dir:
        cache_dir = os.path.expanduser(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)
        model_tag = config["model"]["name"].replace("/", "-")
        dataset_tag = config["dataset"]["name"]
        np.save(
            os.path.join(cache_dir, f"{model_tag}_{dataset_tag}_train_features.npy"),
            train_features,
        )
        np.save(
            os.path.join(cache_dir, f"{model_tag}_{dataset_tag}_train_labels.npy"),
            train_labels,
        )
        np.save(
            os.path.join(cache_dir, f"{model_tag}_{dataset_tag}_test_features.npy"),
            test_features,
        )
        np.save(
            os.path.join(cache_dir, f"{model_tag}_{dataset_tag}_test_labels.npy"),
            test_labels,
        )
        logger.info("Features cached to: %s", cache_dir)

    # Step 4: Train classifier
    classifier = train_classifier(
        train_features=train_features,
        train_labels=train_labels,
        C=config["classifier"]["C"],
        max_iter=config["classifier"]["max_iter"],
        random_state=config["classifier"]["random_state"],
        solver=config["classifier"].get("solver", "lbfgs"),
    )

    # Step 5: Evaluate
    results = evaluate_classifier(
        classifier=classifier,
        test_features=test_features,
        test_labels=test_labels,
    )

    # Save results
    results_dir = config.get("output", {}).get("results_dir", "results")
    save_results(results, results_dir, config)

    # Print summary
    print()
    print("=" * 60)
    print(f"  Model:    {config['model']['name']}")
    print(f"  Dataset:  {config['dataset']['name']}")
    print(f"  C:        {config['classifier']['C']}")
    print(f"  Accuracy: {results['accuracy']:.3f}%")
    print(f"  Correct:  {results['num_correct']} / {results['num_total']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
