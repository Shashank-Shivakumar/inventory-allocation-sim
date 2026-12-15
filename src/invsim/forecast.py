"""Demand forecast used to set replenishment targets.

A Poisson regression (log link) of daily order counts on a time trend and weekly
seasonality, fit by IRLS with numpy. The per-SKU, per-FC-catchment mix comes from a
smoothed trailing window of observed item demand.
"""
import numpy as np


def _design(days: np.ndarray) -> np.ndarray:
    d = np.asarray(days, dtype=float)
    return np.column_stack([
        np.ones_like(d), d,
        np.sin(2 * np.pi * (d % 7) / 7.0), np.cos(2 * np.pi * (d % 7) / 7.0),
    ])


def fit_poisson_glm(X: np.ndarray, y: np.ndarray, n_iter: int = 50, tol: float = 1e-8) -> np.ndarray:
    """Poisson GLM with log link via iteratively reweighted least squares."""
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-9))
    for _ in range(n_iter):
        eta = np.clip(X @ beta, -20, 20)
        mu = np.exp(eta)
        z = eta + (y - mu) / mu
        W = mu
        XtW = X.T * W
        new = np.linalg.solve(XtW @ X + 1e-9 * np.eye(X.shape[1]), XtW @ z)
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    return beta


def forecast_orders(history_counts: np.ndarray, history_days: np.ndarray,
                    future_days: np.ndarray) -> np.ndarray:
    """Fit on history and predict expected orders for future_days."""
    beta = fit_poisson_glm(_design(history_days), history_counts.astype(float))
    return np.exp(_design(future_days) @ beta)


def catchment_item_rates(item_counts: np.ndarray, window: int, smoothing: float = 0.5) -> np.ndarray:
    """Smoothed share of items per (FC, SKU) over trailing `window` days.

    item_counts: (n_days, n_fc, n_sku). Returns (n_fc, n_sku) shares summing to 1.
    """
    recent = item_counts[-window:].sum(axis=0) + smoothing
    return recent / recent.sum()


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.mean(np.abs(actual - predicted) / np.maximum(actual, 1.0)))
