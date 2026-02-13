"""Logistic regression classifier for linear probe evaluation.

Trains a scikit-learn LogisticRegression model on CLIP image features
and evaluates classification accuracy on a held-out test set.
"""

import logging
from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def train_classifier(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    C: float = 0.316,
    max_iter: int = 1000,
    random_state: int = 0,
    solver: str = "lbfgs",
) -> LogisticRegression:
    """Train a logistic regression classifier on extracted features.

    Args:
        train_features: Training feature matrix, shape [N, embed_dim].
        train_labels: Training label vector, shape [N].
        C: Inverse regularization strength. Smaller values mean stronger
            regularization. Should be tuned via cross-validation.
        max_iter: Maximum number of solver iterations.
        random_state: Random seed for reproducibility.
        solver: Optimization algorithm (default: "lbfgs").

    Returns:
        Fitted LogisticRegression classifier.
    """
    logger.info(
        "Training logistic regression (C=%.4f, max_iter=%d, solver=%s)",
        C,
        max_iter,
        solver,
    )
    logger.info(
        "Training data: %d samples, %d features",
        train_features.shape[0],
        train_features.shape[1],
    )

    classifier = LogisticRegression(
        random_state=random_state,
        C=C,
        max_iter=max_iter,
        solver=solver,
        verbose=1,
    )
    classifier.fit(train_features, train_labels)

    logger.info("Classifier training complete")
    return classifier


def evaluate_classifier(
    classifier: LogisticRegression,
    test_features: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, float]:
    """Evaluate classifier accuracy on test features.

    Args:
        classifier: Trained LogisticRegression classifier.
        test_features: Test feature matrix, shape [N, embed_dim].
        test_labels: Ground truth test labels, shape [N].

    Returns:
        Dictionary containing evaluation metrics:
            - accuracy: Classification accuracy as a percentage.
            - num_correct: Number of correctly classified samples.
            - num_total: Total number of test samples.
    """
    predictions = classifier.predict(test_features)
    num_correct = int(np.sum(predictions == test_labels))
    num_total = len(test_labels)
    accuracy = num_correct / num_total * 100.0

    logger.info("Accuracy = %.3f%% (%d / %d)", accuracy, num_correct, num_total)

    return {
        "accuracy": accuracy,
        "num_correct": num_correct,
        "num_total": num_total,
    }
