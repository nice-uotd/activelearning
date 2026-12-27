"""Spillover propagation channels, OLS training, LOFO beta calibration, and sequential batch rescoring."""

import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .error_model import predict_error_risk
from .features import FEATURE_NAMES

CHANNELS = ("one_hop", "two_hop", "shared_target")
SENDER_TERMS = ("one", "p_sender")
RECEIVER_TERMS = ("one", "p_receiver")
BACKGROUND_NAMES = tuple(FEATURE_NAMES) + ("p", "p_squared")


def interaction_term_names(channels: Sequence[str] = CHANNELS) -> Tuple[str, ...]:
    return tuple(f"{c}*{a}*{b}" for c in channels for a in SENDER_TERMS for b in RECEIVER_TERMS)


class PropagationState:
    """Sparse sender-normalised propagation operators M1, M2, M3 for one active-learning state (Eq. 4)."""

    def __init__(
        self,
        state: Dict[str, np.ndarray],
        sources: np.ndarray,
        features: np.ndarray,
        use_gpu: bool = True,
    ) -> None:
        self.src = np.asarray(sources, dtype=np.int64)
        self.F = np.asarray(features, dtype=np.float64)

        receiver, sender = state["edges_0"]
        cand_target, cand_source = state["edges_1"]
        cand_weight = state["weights_1"].astype(np.float64)
        n = len(state["x"])
        self.n = n

        adj = sp.csr_matrix((np.ones(len(receiver), dtype=np.float64), (receiver, sender)), shape=(n, n))
        adj.data[:] = 1.0
        degree = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
        inv_deg = sp.diags(1.0 / degree)

        cand_mat = sp.csr_matrix((cand_weight, (cand_source, cand_target)), shape=(n, n))
        target_mass = np.maximum(np.asarray(cand_mat.sum(axis=0)).ravel(), 1e-12)
        inv_target = sp.diags(1.0 / target_mass)

        # M1 = A D^{-1}, M2 = M1^2, M3 = K diag(d^{-1}) K^T (stored as sparse factors)
        m1 = (adj @ inv_deg).tocsr()
        self.ops: Dict[str, Tuple[sp.csr_matrix, ...]] = {
            "one_hop": (m1,),
            "two_hop": (m1, m1),
            "shared_target": (cand_mat, (inv_target @ cand_mat.T).tocsr()),
        }
        self.ops_t: Dict[str, Tuple[sp.csr_matrix, ...]] = {
            c: tuple(op.T.tocsr() for op in reversed(ops)) for c, ops in self.ops.items()
        }
        # Diagonal entries removed via diag(M_c) <- 0
        self.self_diag: Dict[str, np.ndarray] = {
            c: (
                ops[0].diagonal().astype(np.float64)
                if len(ops) == 1
                else np.asarray(ops[0].multiply(ops[1].T).sum(axis=1)).ravel()
            )
            for c, ops in self.ops.items()
        }

        # Optional CUDA sparse acceleration for large graphs (identical arithmetic)
        self._gpu = None
        if use_gpu and os.environ.get("LSR_ACTIVE_GPU", "1") != "0":
            try:
                import torch

                if torch.cuda.is_available():

                    def to_gpu(mat: sp.csr_matrix):
                        mat = mat.tocsr()
                        return torch.sparse_csr_tensor(
                            torch.from_numpy(mat.indptr.astype(np.int64)),
                            torch.from_numpy(mat.indices.astype(np.int64)),
                            torch.from_numpy(mat.data.astype(np.float64)),
                            size=mat.shape,
                            device="cuda",
                        )

                    self._gpu = (
                        torch,
                        {c: tuple(to_gpu(o) for o in reversed(ops)) for c, ops in self.ops.items()},
                        {c: tuple(to_gpu(o) for o in reversed(self.ops_t[c])) for c in self.ops_t},
                    )
            except Exception:
                self._gpu = None

    def forward(self, channel: str, vec: np.ndarray) -> np.ndarray:
        """Compute sum_{s != u} M_c[u, s] vec[s] for all nodes u."""
        if self._gpu is not None:
            torch, ops, _ = self._gpu
            t = torch.as_tensor(np.ascontiguousarray(vec, dtype=np.float64), device="cuda")
            for op in ops[channel]:
                t = torch.sparse.mm(op, t.unsqueeze(1)).squeeze(1)
            return t.cpu().numpy() - self.self_diag[channel] * vec
        out = vec
        for op in reversed(self.ops[channel]):
            out = op @ out
        return out - self.self_diag[channel] * vec

    def backward(self, channel: str, vec: np.ndarray) -> np.ndarray:
        """Compute sum_{u != s} vec[u] M_c[u, s] for all nodes s."""
        if self._gpu is not None:
            torch, _, ops_t = self._gpu
            t = torch.as_tensor(np.ascontiguousarray(vec, dtype=np.float64), device="cuda")
            for op in ops_t[channel]:
                t = torch.sparse.mm(op, t.unsqueeze(1)).squeeze(1)
            return t.cpu().numpy() - self.self_diag[channel] * vec
        out = vec
        for op in reversed(self.ops_t[channel]):
            out = op @ out
        return out - self.self_diag[channel] * vec


def build_intervention_rows(
    before: PropagationState,
    after_sources: np.ndarray,
    after_risk: np.ndarray,
    hidden_fold_sources: Sequence[int],
    error_model: Dict,
    channels: Sequence[str] = CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct regression rows (background, spillover link terms, Delta P) for one fold restoration (Eq. 3 & 6)."""
    p_before = predict_error_risk(error_model, before.F)
    row_of = {int(s): i for i, s in enumerate(before.src.tolist())}
    after_list = [int(s) for s in after_sources.tolist()]
    hidden_list = [int(s) for s in hidden_fold_sources]

    if set(row_of) != set(after_list) | set(hidden_list) or (set(after_list) & set(hidden_list)):
        raise ValueError("Fold refit pool must equal the full unlabelled pool plus the held-out fold.")

    recv_idx = np.asarray([row_of[s] for s in after_list], dtype=np.int64)
    send_idx = np.asarray([row_of[s] for s in hidden_list], dtype=np.int64)
    recv_nodes = before.src[recv_idx]

    psi = {
        "one": np.zeros(before.n, dtype=np.float64),
        "p_sender": np.zeros(before.n, dtype=np.float64),
    }
    psi["one"][before.src[send_idx]] = 1.0
    psi["p_sender"][before.src[send_idx]] = p_before[send_idx]

    phi = {
        "one": np.ones(len(recv_idx), dtype=np.float64),
        "p_receiver": p_before[recv_idx],
    }

    link_cols = []
    for c in channels:
        for a in SENDER_TERMS:
            reach = before.forward(c, psi[a])[recv_nodes]
            for b in RECEIVER_TERMS:
                link_cols.append(phi[b] * reach)

    background = np.column_stack([before.F[recv_idx], p_before[recv_idx], p_before[recv_idx] ** 2])
    target_drop = p_before[recv_idx] - np.asarray(after_risk, dtype=np.float64)
    return background, np.column_stack(link_cols), target_drop


def _fit_ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ordinary least squares with column scaling for numerical conditioning."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    design = np.column_stack([(X - mean) / std, np.ones(len(X), dtype=np.float64)])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    slope = coef[:-1] / std
    intercept = float(coef[-1] - mean @ slope)
    return slope, intercept


def train_spillover_model(
    fold_parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    channels: Sequence[str] = CHANNELS,
) -> Dict:
    """Fit spillover link matrices {W_c} via OLS (Eq. 6) and calibrate beta via LOFO origin regression (Section 4.4)."""
    k_bg = len(BACKGROUND_NAMES)
    full_mats = [np.column_stack([bg, links]) for bg, links, _ in fold_parts]

    num, den = 0.0, 0.0
    sse_base, sse_full, improved_folds = [], [], 0
    for held in range(len(fold_parts)):
        rest = [i for i in range(len(fold_parts)) if i != held]
        y_trn = np.concatenate([fold_parts[i][2] for i in rest])
        w0, b0 = _fit_ols(np.vstack([fold_parts[i][0] for i in rest]), y_trn)
        w1, b1 = _fit_ols(np.vstack([full_mats[i] for i in rest]), y_trn)

        bg_val, links_val, y_val = fold_parts[held]
        err_base = y_val - (bg_val @ w0 + b0)
        pred_links = links_val @ w1[k_bg:]
        err_full = y_val - (bg_val @ w1[:k_bg] + b1) - pred_links

        sse_base.append(float(err_base @ err_base))
        sse_full.append(float(err_full @ err_full))
        improved_folds += int(sse_full[-1] < sse_base[-1])

        bg_resid = y_val - (bg_val @ w1[:k_bg] + b1)
        gc = pred_links - pred_links.mean()
        rc = bg_resid - bg_resid.mean()
        num += float(gc @ rc)
        den += float(gc @ gc)

    pooled_slope = num / max(den, 1e-12)
    beta = float(np.clip(pooled_slope, 0.0, 1.0))

    y_all = np.concatenate([part[2] for part in fold_parts])
    w_all, intercept_all = _fit_ols(np.vstack(full_mats), y_all)

    return {
        "schema": "lsr_active_spillover_model",
        "background": list(BACKGROUND_NAMES),
        "channels": list(channels),
        "terms": list(interaction_term_names(channels)),
        "background_weights": w_all[:k_bg].tolist(),
        "link_weights": w_all[k_bg:].tolist(),
        "intercept": intercept_all,
        "beta": beta,
        "lofo_calibration_slope": float(pooled_slope),
        "lofo_improved_folds": int(improved_folds),
        "lofo_sse_base": sse_base,
        "lofo_sse_full": sse_full,
    }


def spillover_scores(
    state: PropagationState,
    risk: np.ndarray,
    spillover_model: Dict,
    alive: np.ndarray = None,
) -> np.ndarray:
    """Compute H_r(s) = sum_{u in U_bar \\ {s}} g_{us}(r(u)) for every candidate s (Eq. 7)."""
    channels = spillover_model["channels"]
    weights = dict(zip(spillover_model["terms"], spillover_model["link_weights"]))
    src, n = state.src, state.n
    if alive is None:
        alive = np.ones(len(risk), dtype=bool)

    one_vec = np.zeros(n, dtype=np.float64)
    mass_vec = np.zeros(n, dtype=np.float64)
    one_vec[src[alive]] = 1.0
    mass_vec[src] = risk * alive

    total = np.zeros(len(risk), dtype=np.float64)
    for c in channels:
        per_count = weights[f"{c}*one*one"] + weights[f"{c}*p_sender*one"] * risk
        per_mass = weights[f"{c}*one*p_receiver"] + weights[f"{c}*p_sender*p_receiver"] * risk
        total += (
            per_count * state.backward(c, one_vec)[src]
            + per_mass * state.backward(c, mass_vec)[src]
        )
    return total


def select_batch(
    state: PropagationState,
    initial_risk: np.ndarray,
    spillover_model: Dict,
    batch_size: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Sequentially select a batch of queries using residual-risk updates and rescoring (Algorithm 1, Eq. 7–8)."""
    channels = spillover_model["channels"]
    beta = float(spillover_model["beta"])
    weights = dict(zip(spillover_model["terms"], spillover_model["link_weights"]))
    src, n = state.src, state.n

    # Sender risk P(s) stays fixed during batch selection while receiver risk r(u) updates (Section 4.2 & 4.3)
    per_count = {c: weights[f"{c}*one*one"] + weights[f"{c}*p_sender*one"] * initial_risk for c in channels}
    per_mass = {c: weights[f"{c}*one*p_receiver"] + weights[f"{c}*p_sender*p_receiver"] * initial_risk for c in channels}

    def compute_hr(residual: np.ndarray, alive_mask: np.ndarray) -> np.ndarray:
        one_vec = np.zeros(n, dtype=np.float64)
        mass_vec = np.zeros(n, dtype=np.float64)
        one_vec[src[alive_mask]] = 1.0
        mass_vec[src] = residual * alive_mask
        total = np.zeros(len(initial_risk), dtype=np.float64)
        for c in channels:
            total += (
                per_count[c] * state.backward(c, one_vec)[src]
                + per_mass[c] * state.backward(c, mass_vec)[src]
            )
        return total

    alive = np.ones(len(initial_risk), dtype=bool)
    residual = initial_risk.astype(np.float64).copy()
    hr = compute_hr(residual, alive)

    chosen: List[int] = []
    direct_gain = 0.0
    spillover_gain = 0.0
    for _ in range(batch_size):
        scores = np.where(alive, residual + beta * hr, -np.inf)
        best = np.flatnonzero(scores == scores.max())
        pick = int(best[np.argmin(src[best])])  # deterministic tie-break by smallest source ID
        chosen.append(pick)
        direct_gain += float(residual[pick])
        spillover_gain += float(beta * hr[pick])
        alive[pick] = False

        basis = np.zeros(n, dtype=np.float64)
        basis[src[pick]] = 1.0
        delta_risk = np.zeros(len(initial_risk), dtype=np.float64)
        for c in channels:
            delta_risk += (per_count[c][pick] + per_mass[c][pick] * residual) * state.forward(c, basis)[src]

        residual = np.clip(residual - beta * delta_risk, 0.0, 1.0)
        residual[pick] = 0.0
        hr = compute_hr(residual, alive)

    chosen_arr = np.asarray(chosen, dtype=np.int64)
    summary = {
        "beta": beta,
        "predicted_direct_gain": direct_gain,
        "predicted_spillover_gain": spillover_gain,
        "expected_errors_before": float(initial_risk.sum()),
        "expected_errors_after": float(residual.sum()),
    }
    return chosen_arr, summary


def save_spillover_model(path: Path, model: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def load_spillover_model(path: Path) -> Dict:
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(model.get("channels", ())) != CHANNELS:
        raise ValueError(f"Expected spillover channels {CHANNELS}, got {model.get('channels')}.")
    return model
