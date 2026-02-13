"""Dataset loading and preparation for linear probe evaluation.

Supports loading standard image classification datasets with CLIP
preprocessing applied as the image transform.
"""

import logging
import os
from typing import Callable, Tuple

from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100

logger = logging.getLogger(__name__)

# Registry of supported datasets
_DATASETS = {
    "cifar100": {
        "class": CIFAR100,
        "num_classes": 100,
        "description": "CIFAR-100 (100 classes, 50k train / 10k test)",
    },
}


def get_supported_datasets() -> list:
    """Return list of supported dataset names."""
    return list(_DATASETS.keys())


def load_dataset(
    name: str,
    root: str,
    preprocess: Callable,
    batch_size: int = 100,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, int]:
    """Load a dataset and return train/test DataLoaders.

    Args:
        name: Dataset name (e.g., "cifar100").
        root: Root directory for dataset download/cache.
        preprocess: CLIP preprocessing transform to apply to images.
        batch_size: Batch size for DataLoaders.
        num_workers: Number of worker processes for data loading.

    Returns:
        Tuple of (train_loader, test_loader, num_classes).

    Raises:
        ValueError: If dataset name is not supported.
    """
    name = name.lower()
    if name not in _DATASETS:
        supported = ", ".join(get_supported_datasets())
        raise ValueError(
            f"Dataset '{name}' is not supported. Choose from: {supported}"
        )

    root = os.path.expanduser(root)
    dataset_info = _DATASETS[name]

    logger.info("Loading dataset: %s", dataset_info["description"])
    logger.info("Dataset root: %s", root)

    train_dataset = dataset_info["class"](
        root=root, download=True, train=True, transform=preprocess
    )
    test_dataset = dataset_info["class"](
        root=root, download=True, train=False, transform=preprocess
    )

    logger.info("Train samples: %d", len(train_dataset))
    logger.info("Test samples: %d", len(test_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    return train_loader, test_loader, dataset_info["num_classes"]
