"""From-scratch DSP and adaptive filtering routines."""

from __future__ import annotations

import time

import numpy as np
from scipy import signal


def scratch_fir(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply an FIR filter manually using direct convolution."""
    x = np.asarray(x, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    y = np.zeros(len(x) + len(b) - 1, dtype=np.float64)
    for k, coefficient in enumerate(b):
        y[k:k + len(x)] += coefficient * x
    return y


def lms(d: np.ndarray, x: np.ndarray, mu: float, length: int,
        weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run a from-scratch LMS adaptive filter."""
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if d.shape != x.shape:
        raise ValueError("d and x must have the same shape")
    if mu <= 0:
        raise ValueError("mu must be positive")

    w = np.zeros(length, dtype=np.float64) if weights is None else weights.astype(np.float64).copy()
    if w.size != length:
        raise ValueError("weights must have filter length")

    y = np.zeros_like(d)
    e = np.zeros_like(d)
    mse = np.zeros_like(d)

    start = time.perf_counter()
    for n in range(d.size):
        reference = np.zeros(length, dtype=np.float64)
        available_values = x[max(0, n - length + 1):n + 1][::-1]
        reference[:available_values.size] = available_values
        y[n] = np.dot(w, reference)
        e[n] = d[n] - y[n]
        w = w + mu * e[n] * reference
        mse[n] = e[n] * e[n]
    elapsed = time.perf_counter() - start
    return y, e, mse, elapsed


def nlms(d: np.ndarray, x: np.ndarray, mu: float, length: int,
         epsilon: float = 1e-8,
         weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run a from-scratch normalized LMS adaptive filter."""
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if d.shape != x.shape:
        raise ValueError("d and x must have the same shape")
    if mu <= 0:
        raise ValueError("mu must be positive")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")

    w = np.zeros(length, dtype=np.float64) if weights is None else weights.astype(np.float64).copy()
    if w.size != length:
        raise ValueError("weights must have filter length")

    y = np.zeros_like(d)
    e = np.zeros_like(d)
    mse = np.zeros_like(d)

    start = time.perf_counter()
    for n in range(d.size):
        reference = np.zeros(length, dtype=np.float64)
        available_values = x[max(0, n - length + 1):n + 1][::-1]
        reference[:available_values.size] = available_values
        y[n] = np.dot(w, reference)
        e[n] = d[n] - y[n]
        energy = np.dot(reference, reference)
        w = w + mu * e[n] * reference / (epsilon + energy)
        mse[n] = e[n] * e[n]
    elapsed = time.perf_counter() - start
    return y, e, mse, elapsed


def fit_nlms_weights(d: np.ndarray, x: np.ndarray, mu: float,
                     length: int, epsilon: float = 1e-8) -> tuple[np.ndarray, float]:
    """Train NLMS weights on a noise-only calibration segment."""
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if d.shape != x.shape:
        raise ValueError("d and x must have the same shape")
    if mu <= 0 or epsilon < 0:
        raise ValueError("mu must be positive and epsilon non-negative")
    if length <= 0:
        raise ValueError("length must be positive")

    weights = np.zeros(length, dtype=np.float64)
    start = time.perf_counter()
    for n in range(d.size):
        reference = np.zeros(length, dtype=np.float64)
        available = x[max(0, n - length + 1):n + 1][::-1]
        reference[:available.size] = available
        error = d[n] - np.dot(weights, reference)
        energy = np.dot(reference, reference)
        weights += mu * error * reference / (epsilon + energy)
    return weights, time.perf_counter() - start
