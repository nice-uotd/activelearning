"""Graph state construction from backbone embeddings and structural triples."""

from typing import Dict, Sequence, Tuple

import numpy as np

from .data import KGDataset

TOP_CANDIDATES = 5
CANDIDATE_TEMPERATURE = 0.1


def topk_cosine_candidates(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    k: int = TOP_CANDIDATES,
    chunk_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve the k nearest target entities by raw cosine similarity."""
    a = np.ascontiguousarray(embeddings[left], dtype=np.float32)
    b = np.ascontiguousarray(embeddings[right], dtype=np.float32)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)

    out_idx = np.zeros((len(a), k), dtype=np.int64)
    out_sim = np.zeros((len(a), k), dtype=np.float32)
    for start in range(0, len(a), chunk_size):
        end = min(start + chunk_size, len(a))
        sims = a[start:end] @ b.T
        if k < sims.shape[1]:
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(sims.shape[1]), sims.shape)
        rows = np.arange(len(part))[:, None]
        vals = sims[rows, part]
        order = np.argsort(-vals, axis=1)
        out_idx[start:end] = part[rows, order]
        out_sim[start:end] = vals[rows, order]

    return np.asarray(right, dtype=np.int64)[out_idx], out_sim


def build_graph_state(
    dataset: KGDataset,
    embeddings: np.ndarray,
    known_pairs: Sequence[Tuple[int, int]],
    unlabelled_sources: np.ndarray,
    unlabelled_targets: np.ndarray,
    k_candidates: int = TOP_CANDIDATES,
    temperature: float = CANDIDATE_TEMPERATURE,
) -> Dict[str, np.ndarray]:
    """Build node statistics, undirected adjacency, and softmax candidate weights K.

    All quantities are derived strictly from the current labelled set, source/target
    graph structure, and backbone embeddings without accessing any unlabelled truth.
    """
    n = dataset.num_entities
    structural = dataset.undirected_edges
    degree = np.bincount(structural[:, 0], minlength=n)

    known_arr = np.asarray(known_pairs, dtype=np.int64).reshape(-1, 2)
    known_nodes = np.unique(known_arr.ravel())
    left = np.asarray(unlabelled_sources, dtype=np.int64)
    right = np.asarray(unlabelled_targets, dtype=np.int64)

    candidates, scores = topk_cosine_candidates(embeddings, left, right, k=k_candidates)
    weights = np.exp((scores - scores.max(axis=1, keepdims=True)) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)

    x = np.zeros((n, 16), dtype=np.float32)
    x[dataset.source_ids, 0] = 1.0
    x[dataset.target_ids, 1] = 1.0
    x[:, 2] = np.log1p(degree) / max(float(np.log1p(degree.max())), 1.0)
    x[known_nodes, 3] = 1.0
    x[:, 5] = len(known_arr) / max(len(dataset.reference_pairs), 1)
    x[left, 6] = -(weights * np.log(weights + 1e-12)).sum(axis=1) / np.log(k_candidates)
    x[left, 7] = scores[:, 0] - scores[:, 1]
    x[left, 8] = scores[:, 0]
    x[left, 9] = scores[:, 1]

    incoming = np.bincount(candidates.ravel(), weights=weights.ravel(), minlength=n)
    top1_counts = np.bincount(candidates[:, 0], minlength=n)
    x[:, 10] = np.log1p(incoming) / np.log1p(len(left))
    x[:, 11] = np.log1p(top1_counts) / np.log1p(len(left))

    known_flags = np.zeros(n, dtype=np.float64)
    known_flags[known_nodes] = 1.0
    anchor_neighbours = np.bincount(structural[:, 0], weights=known_flags[structural[:, 1]], minlength=n)
    x[:, 12] = anchor_neighbours / np.maximum(degree, 1)

    _, cover_l = topk_cosine_candidates(embeddings, left, known_arr[:, 0], k=1)
    _, cover_r = topk_cosine_candidates(embeddings, right, known_arr[:, 1], k=1)
    x[left, 13] = cover_l[:, 0]
    x[right, 14] = cover_r[:, 0]
    x[left, 15] = 1.0

    source_repeat = np.repeat(left, k_candidates)
    target_flat = candidates.ravel()
    margin = (scores[:, 0] - scores[:, 1]).astype(np.float64)

    if not np.isfinite(x).all():
        raise FloatingPointError("Non-finite values in graph state features.")

    return {
        "x": x,
        "sources": left.copy(),
        "margin": margin,
        "edges_0": structural.T.astype(np.int64),
        "weights_0": np.ones(len(structural), dtype=np.float32),
        "edges_1": np.stack([target_flat, source_repeat]).astype(np.int64),
        "weights_1": weights.ravel().astype(np.float32),
    }
