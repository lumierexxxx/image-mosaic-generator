"""Similarity metrics between an image and its mosaic."""

from typing import Dict

import numpy as np
from skimage.metrics import structural_similarity


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    """Raise ``ValueError`` if two images cannot be compared."""
    if a.shape != b.shape:
        raise ValueError(f"Images must have the same shape, got {a.shape} and {b.shape}")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error over all pixels and channels.

    Parameters
    ----------
    a, b : np.ndarray
        Images of the same shape.

    Returns
    -------
    float
        MSE on the 0-255 scale (0 means identical).
    """
    _check_pair(a, b)
    diff = a.astype(np.float32) - b.astype(np.float32)
    return float(np.mean(diff * diff))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB.

    Parameters
    ----------
    a, b : np.ndarray
        ``uint8`` images of the same shape.

    Returns
    -------
    float
        PSNR in dB, ``inf`` for identical images.
    """
    err = mse(a, b)
    return float("inf") if err == 0 else float(10 * np.log10(255.0 ** 2 / err))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity (scikit-image), averaged over RGB channels.

    Parameters
    ----------
    a, b : np.ndarray
        ``uint8`` RGB images of the same shape.

    Returns
    -------
    float
        SSIM in [-1, 1]; 1 means identical.
    """
    _check_pair(a, b)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def tile_agreement(idx_a: np.ndarray, idx_b: np.ndarray) -> float:
    """Fraction of cells that were assigned the same tile in two mosaics.

    Parameters
    ----------
    idx_a, idx_b : np.ndarray
        Per-cell tile indices (or keys mapped to indices) of equal shape.

    Returns
    -------
    float
        Value in [0, 1].
    """
    _check_pair(idx_a, idx_b)
    return float(np.mean(idx_a == idx_b))


def all_metrics(original: np.ndarray, mosaic: np.ndarray) -> Dict[str, float]:
    """MSE, PSNR and SSIM in one dict.

    Parameters
    ----------
    original, mosaic : np.ndarray
        Images of the same shape.

    Returns
    -------
    dict
        Keys ``"mse"``, ``"psnr"``, ``"ssim"``.
    """
    return {"mse": mse(original, mosaic), "psnr": psnr(original, mosaic), "ssim": ssim(original, mosaic)}
