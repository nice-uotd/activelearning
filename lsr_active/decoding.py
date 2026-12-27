"""Cross-domain similarity local scaling (CSLS) decoding and entity alignment metrics."""

from typing import Dict, Tuple

import numpy as np


def _normalise_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def _csls_neighbourhood_means(
    left_emb: np.ndarray,
    right_emb: np.ndarray,
    csls_k: int,
    chunk_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_left, n_right = len(left_emb), len(right_emb)
    k_l = min(csls_k, n_right)
    k_r = min(csls_k, n_left)
    r_left = np.zeros(n_left, dtype=np.float32)
    r_right = np.zeros(n_right, dtype=np.float32)

    for start in range(0, n_left, chunk_size):
        end = min(start + chunk_size, n_left)
        sim = left_emb[start:end] @ right_emb.T
        vals = np.partition(sim, -k_l, axis=1)[:, -k_l:] if k_l < n_right else sim
        r_left[start:end] = vals.mean(axis=1)

    for start in range(0, n_right, chunk_size):
        end = min(start + chunk_size, n_right)
        sim = right_emb[start:end] @ left_emb.T
        vals = np.partition(sim, -k_r, axis=1)[:, -k_r:] if k_r < n_left else sim
        r_right[start:end] = vals.mean(axis=1)

    return r_left, r_right


def csls_to_unit_scores(csls_values: np.ndarray) -> np.ndarray:
    """Order-preserving map from cosine CSLS in [-4, 4] to [0, 1] for shared feature extraction."""
    return (np.asarray(csls_values, dtype=np.float32) + 4.0) / 8.0


def csls_topk(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    csls_k: int = 10,
    top_k: int = 10,
    chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute top-k CSLS target predictions and raw CSLS scores in memory-bounded blocks."""
    a = _normalise_rows(embeddings[left])
    b = _normalise_rows(embeddings[right])
    n_left, n_right = len(a), len(b)
    k_out = min(top_k, n_right)
    r_left, r_right = _csls_neighbourhood_means(a, b, csls_k=csls_k, chunk_size=chunk_size)

    out_idx = np.zeros((n_left, k_out), dtype=np.int64)
    out_val = np.zeros((n_left, k_out), dtype=np.float32)
    for start in range(0, n_left, chunk_size):
        end = min(start + chunk_size, n_left)
        csls = 2.0 * (a[start:end] @ b.T) - r_left[start:end, None] - r_right[None, :]
        if k_out < n_right:
            part = np.argpartition(-csls, k_out - 1, axis=1)[:, :k_out]
        else:
            part = np.broadcast_to(np.arange(n_right, dtype=np.int64), csls.shape)
        rows = np.arange(len(part))[:, None]
        vals = csls[rows, part]
        order = np.argsort(-vals, axis=1)
        out_idx[start:end] = part[rows, order]
        out_val[start:end] = vals[rows, order]

    return np.asarray(right, dtype=np.int64)[out_idx], out_val


def csls_gold_ranks(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    oracle: Dict[int, int],
    csls_k: int = 10,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute exact 1-based CSLS ranks of gold targets over the full unlabelled target pool."""
    a = _normalise_rows(embeddings[left])
    b = _normalise_rows(embeddings[right])
    r_left, r_right = _csls_neighbourhood_means(a, b, csls_k=csls_k, chunk_size=chunk_size)

    col_of = {int(t): j for j, t in enumerate(np.asarray(right, dtype=np.int64).tolist())}
    gold_cols = np.asarray([col_of[oracle[int(s)]] for s in np.asarray(left, dtype=np.int64).tolist()], dtype=np.int64)
    ranks = np.zeros(len(left), dtype=np.int64)
    for start in range(0, len(left), chunk_size):
        end = min(start + chunk_size, len(left))
        csls = 2.0 * (a[start:end] @ b.T) - r_left[start:end, None] - r_right[None, :]
        gold_scores = csls[np.arange(end - start), gold_cols[start:end]]
        ranks[start:end] = 1 + (csls > gold_scores[:, None]).sum(axis=1)
    return ranks


def evaluate_csls(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    oracle: Dict[int, int],
    csls_k: int = 10,
    chunk_size: int = 1024,
) -> Dict[str, float]:
    """Compute exact Hits@1, Hits@10, and MRR under CSLS decoding."""
    ranks = csls_gold_ranks(embeddings, left, right, oracle, csls_k=csls_k, chunk_size=chunk_size).astype(np.float64)
    return {
        "hits1": float(100.0 * (ranks == 1).mean()),
        "hits10": float(100.0 * (ranks <= 10).mean()),
        "mrr": float(100.0 * (1.0 / ranks).mean()),
        "count": int(len(ranks)),
    }


def evaluate_rankings(
    sources: np.ndarray,
    top_targets: np.ndarray,
    oracle: Dict[int, int],
) -> Dict[str, float]:
    """Compute Hits@1, Hits@10, and MRR from ranked top-k target predictions."""
    hits1 = 0
    hits10 = 0
    rr_sum = 0.0
    total = len(sources)
    for i, src in enumerate(sources.tolist()):
        true_tgt = oracle[int(src)]
        matches = np.flatnonzero(top_targets[i] == true_tgt)
        if len(matches) > 0:
            rank = int(matches[0]) + 1
            if rank == 1:
                hits1 += 1
            if rank <= 10:
                hits10 += 1
            rr_sum += 1.0 / rank
    return {
        "hits1": 100.0 * hits1 / max(total, 1),
        "hits10": 100.0 * hits10 / max(total, 1),
        "mrr": 100.0 * rr_sum / max(total, 1),
        "count": int(total),
    }
