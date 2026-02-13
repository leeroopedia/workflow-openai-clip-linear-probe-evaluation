"""CLIP feature extraction for linear probe evaluation.

Uses a frozen CLIP vision encoder to extract image feature vectors
from dataset batches, producing NumPy arrays suitable for
scikit-learn classifiers.
"""

import logging
from typing import Callable, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_clip_model(
    model_name: str, device: str = "auto"
) -> Tuple[torch.nn.Module, Callable, torch.device]:
    """Load a pretrained CLIP model and preprocessing transform.

    Args:
        model_name: CLIP model name (e.g., "ViT-B/32") or path to checkpoint.
        device: Target device ("cuda", "cpu", or "auto" for auto-detection).

    Returns:
        Tuple of (model, preprocess_transform, device).
    """
    try:
        import clip
    except ImportError:
        raise ImportError(
            "The 'clip' package is required. Install it with:\n"
            "  pip install git+https://github.com/openai/CLIP.git"
        )

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    resolved_device = torch.device(device)
    logger.info("Loading CLIP model: %s on %s", model_name, resolved_device)

    model, preprocess = clip.load(model_name, device=resolved_device)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model loaded (%.1fM parameters)", param_count / 1e6)

    return model, preprocess, resolved_device


def extract_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract image features from a dataset using the CLIP vision encoder.

    Iterates over all batches in the DataLoader, encodes images through
    the frozen CLIP vision encoder, and accumulates feature vectors and
    labels as NumPy arrays.

    Args:
        model: Loaded CLIP model (kept in eval mode, no gradients).
        dataloader: DataLoader yielding (images, labels) batches.
        device: Device for computation.
        normalize: Whether to L2-normalize feature vectors.

    Returns:
        Tuple of (features, labels) as NumPy arrays.
        features shape: [N, embed_dim]
        labels shape: [N]
    """
    all_features = []
    all_labels = []

    logger.info(
        "Extracting features from %d batches...", len(dataloader)
    )

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting features"):
            features = model.encode_image(images.to(device))

            if normalize:
                features = features / features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu())
            all_labels.append(labels)

    features = torch.cat(all_features).numpy()
    labels = torch.cat(all_labels).numpy()

    logger.info(
        "Extracted features: shape=%s, dtype=%s",
        features.shape,
        features.dtype,
    )

    return features, labels
