"""Error risk predictor P(u) trained via five-fold cross-fitting and nested CV (Sections 4.1 & 4.4)."""

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from .features import FEATURE_NAMES

FOLDS = 5
L2_GRID = (0.1, 1.0, 10.0, 100.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def assign_folds(sources: Iterable[int], salt: str = "lsr_active", num_folds: int = FOLDS) -> Dict[int, int]:
    """Assign each source entity deterministically to a balanced hash fold."""

    def sort_key(entity_id: int) -> bytes:
        return hashlib.blake2b(f"{salt}:{entity_id}".encode("utf-8"), digest_size=8).digest()

    ordered = sorted((int(s) for s in sources), key=sort_key)
    return {entity_id: idx % num_folds for idx, entity_id in enumerate(ordered)}


def _fit_logistic_newton(X: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 80) -> np.ndarray:
    """Fit L2-regularised logistic regression with an unpenalised bias term (Equation 2)."""
    Xs = np.column_stack([X, np.ones(len(X), dtype=np.float64)])
    w = np.zeros(Xs.shape[1], dtype=np.float64)
    reg = np.r_[np.ones(Xs.shape[1] - 1, dtype=np.float64), 0.0]
    for _ in range(max_iter):
        p = sigmoid(Xs @ w)
        hessian = (Xs * (p * (1.0 - p))[:, None]).T @ Xs + np.diag(l2 * reg + 1e-8)
        grad = Xs.T @ (p - y) + l2 * reg * w
        step = np.linalg.solve(hessian, grad)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def _fit_standardised(F: np.ndarray, y: np.ndarray, l2: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = F.mean(axis=0)
    std = F.std(axis=0) + 1e-9
    weights = _fit_logistic_newton((F - mean) / std, y, l2)
    return mean, std, weights


def _score_tuple(params: Tuple[np.ndarray, np.ndarray, np.ndarray], F: np.ndarray) -> np.ndarray:
    mean, std, weights = params
    Z = (F - mean) / std
    logits = np.column_stack([Z, np.ones(len(Z), dtype=np.float64)]) @ weights
    return sigmoid(logits)


def predict_error_risk(model: Dict, F: np.ndarray) -> np.ndarray:
    """Predict top-1 error probability P(u) for raw feature matrix F."""
    params = (
        np.asarray(model["mean"], dtype=np.float64),
        np.asarray(model["std"], dtype=np.float64),
        np.asarray(model["weights"], dtype=np.float64),
    )
    return _score_tuple(params, F)


def _select_l2_lofo(
    F: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    l2_grid: Sequence[float] = L2_GRID,
) -> Tuple[float, float]:
    """Select L2 penalty by leave-one-fold-out log loss without touching the evaluation fold."""
    unique_folds = sorted(int(k) for k in np.unique(folds))
    best_loss, best_l2 = np.inf, float(l2_grid[0])
    for l2 in l2_grid:
        loss, count = 0.0, 0
        for fold_id in unique_folds:
            val_mask = folds == fold_id
            trn_mask = ~val_mask
            params = _fit_standardised(F[trn_mask], y[trn_mask], float(l2))
            probs = np.clip(_score_tuple(params, F[val_mask]), 1e-6, 1.0 - 1e-6)
            yv = y[val_mask]
            loss -= float((yv * np.log(probs) + (1.0 - yv) * np.log(1.0 - probs)).sum())
            count += int(val_mask.sum())
        avg_loss = loss / max(count, 1)
        if avg_loss < best_loss:
            best_loss, best_l2 = avg_loss, float(l2)
    return best_l2, best_loss


def train_error_model(
    F: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    l2_grid: Sequence[float] = L2_GRID,
) -> Dict:
    """Train the error risk predictor P(u) via nested cross-validation over held-out folds."""
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    folds = np.asarray(folds, dtype=np.int64)

    # Outer five-fold evaluation with strictly inner LOFO L2 selection
    outer_l2 = []
    held_probs = np.zeros(len(y), dtype=np.float64)
    for k in range(FOLDS):
        outer_mask = folds == k
        inner_mask = ~outer_mask
        l2_k, _ = _select_l2_lofo(F[inner_mask], y[inner_mask], folds[inner_mask], l2_grid)
        outer_l2.append(l2_k)
        params_k = _fit_standardised(F[inner_mask], y[inner_mask], l2_k)
        held_probs[outer_mask] = _score_tuple(params_k, F[outer_mask])

    # Final deployment fit on all |L| out-of-fit seed examples
    best_l2, lofo_logloss = _select_l2_lofo(F, y, folds, l2_grid)
    mean, std, weights = _fit_standardised(F, y, best_l2)

    return {
        "schema": "lsr_active_error_model",
        "features": list(FEATURE_NAMES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": weights.tolist(),
        "l2": best_l2,
        "l2_by_outer_fold": outer_l2,
        "heldout_logloss": float(lofo_logloss),
        "heldout_accuracy": float(((held_probs > 0.5) == y).mean()),
        "examples": int(len(y)),
        "error_rate": float(y.mean()),
    }


def save_error_model(path: Path, model: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def load_error_model(path: Path) -> Dict:
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if model.get("features") != list(FEATURE_NAMES):
        raise ValueError("Loaded error model features do not match FEATURE_NAMES.")
    return model
