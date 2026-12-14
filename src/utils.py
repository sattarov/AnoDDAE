"""
Utility functions for anomaly detection tasks.
This module provides functions for evaluating anomaly detection performance,
setting random seeds for reproducibility, getting the device for PyTorch operations,
and normalizing data.
"""
import random

import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler


def evaluate_anomaly_detection(scores, labels):
    """
    Evaluate anomaly detection performance.

    Two PR-style metrics are reported because they differ and the paper does not
    state which it uses:

    - ``PR-AUC``: trapezoidal ``auc(recall, precision)``, matching the notebooks.
    - ``AP``: ``average_precision_score``, the standard ADBench / DTE "AUC-PR"
      figure, typically higher than the trapezoidal estimate.
    - ``ROC-AUC``: ``roc_auc_score``.

    Args:
        scores: Anomaly scores for the data points (array-like).
        labels: True labels (0 = normal, 1 = anomaly) (array-like).

    Returns:
        dict: ``{"AP", "PR-AUC", "ROC-AUC"}``.
    """
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores).ravel()

    ap = average_precision_score(labels, scores)
    roc_auc = roc_auc_score(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr_auc = auc(recall, precision)

    return {"AP": ap, "PR-AUC": pr_auc, "ROC-AUC": roc_auc}

def set_seed(seed):
    """
    Set random seed for reproducibility.

    Args:
        seed (int): The seed value to use.

    Note:
        Full determinism also requires seeding components that draw their own
        randomness (e.g. ``DataLoader`` shuffling). ``DDAE`` handles this through
        its own ``seed`` argument.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    """
    Get the device to use for PyTorch operations.

    Returns:
        torch.device: The device (CPU or GPU) to use.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_data(X, fit_on=None):
    """
    Normalize the data to zero mean and unit variance.

    Args:
        X (numpy.ndarray): Input data to normalize.
        fit_on (numpy.ndarray, optional): Data used to fit the scaler. When provided,
            the scaler is fit on ``fit_on`` (e.g. the training split) and applied to
            ``X``, which avoids fitting normalization statistics on held-out data.

    Returns:
        numpy.ndarray: Normalized data.
    """
    scaler = StandardScaler()
    fit_on = X if fit_on is None else fit_on
    scaler.fit(fit_on)
    return scaler.transform(X)

def get_batch_size(dataset_size, requested_batch_size=None, target_fraction=0.1):
    """
    Resolve an effective batch size as the nearest power of two to
    ``dataset_size * target_fraction``.

    Args:
        dataset_size (int): Number of samples in the dataset.
        requested_batch_size (int, optional): Desired batch size. When provided it
            takes precedence over the dataset-derived target, so an explicit config
            value is honoured instead of being silently overwritten.
        target_fraction (float): Target used when ``requested_batch_size`` is None.

    Returns:
        int: Effective batch size, a power of two in [8, 8192].
    """
    batch_sizes = [2**i for i in range(3, 14)]  # 8 .. 8192
    target = (
        requested_batch_size
        if requested_batch_size is not None
        else dataset_size * target_fraction
    )
    return min(batch_sizes, key=lambda x: abs(x - target))
