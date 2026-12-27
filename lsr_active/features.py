"""28-dimensional scale-free entity feature extraction for LSR-Active (Section 4.1)."""

from typing import Dict, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .graph_state import CANDIDATE_TEMPERATURE, TOP_CANDIDATES

COMPETITION_FEATURES = (
    "margin",
    "top1_cos",
    "entropy",
    "mutual",
    "rev_gap",
    "log_pop",
    "rev_share",
    "anchor_frac",
    "log_degree",
    "src_cover",
    "tgt_cover",
    "tgt_anchor",
    "nbr_low_margin",
)

CONFIDENCE_FEATURES = (
    "sink_top1",
    "sink_margin",
    "sink_agree",
    "sink_conf",
    "nbr_conf",
    "nbr_open",
    "log_open_nbrs",
)

NEIGHBOURHOOD_FEATURES = (
    "nbr_support",
    "nbr_support_margin",
    "nbr_evidence",
)

RANKED_BASE = ("margin", "sink_top1", "nbr_support", "log_degree")
SCALE_FREE_FEATURES = tuple(f"{name}_pct" for name in RANKED_BASE) + ("top1_rank",)

FEATURE_NAMES = (
    COMPETITION_FEATURES
    + CONFIDENCE_FEATURES
    + NEIGHBOURHOOD_FEATURES
    + SCALE_FREE_FEATURES
)


def _within_pool_percentile(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order / max(len(values) - 1, 1)


def extract_features(
    state: Dict[str, np.ndarray],
    known_pairs: Sequence[Tuple[int, int]],
    pred_sources: np.ndarray,
    pred_top_targets: np.ndarray,
    pred_top_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the 28-dimensional feature matrix F for every unlabelled source.

    Returns:
        sources: shape (|U|,), unlabelled source entity IDs
        F: shape (|U|, 28), raw feature matrix (standardised by the error predictor)
        top1_targets: shape (|U|,), backbone decoded top-1 target IDs
    """
    x = state["x"]
    src = np.asarray(state["sources"], dtype=np.int64)
    margin = np.asarray(state["margin"], dtype=np.float64)
    targets = state["edges_1"][0].reshape(-1, TOP_CANDIDATES)
    cand_sources = state["edges_1"][1].reshape(-1, TOP_CANDIDATES)[:, 0]
    weights = state["weights_1"].reshape(-1, TOP_CANDIDATES).astype(np.float64)
    receiver, sender = state["edges_0"]
    n = len(x)

    # Aspect 1: Candidate competition cues from raw cosine rankings
    raw = x[cand_sources, 8][:, None] + CANDIDATE_TEMPERATURE * (
        np.log(np.maximum(weights, 1e-30)) - np.log(np.maximum(weights[:, :1], 1e-30))
    )
    flat_t, flat_r = targets.ravel(), raw.ravel()
    best_per_target = np.full(n, -np.inf, dtype=np.float64)
    np.maximum.at(best_per_target, flat_t, flat_r)
    mass = np.zeros(n, dtype=np.float64)
    np.add.at(mass, flat_t, np.exp((flat_r - best_per_target[flat_t]) / CANDIDATE_TEMPERATURE))

    raw_top1 = targets[:, 0]
    popularity = np.bincount(raw_top1, minlength=n)
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[cand_sources] = np.arange(len(cand_sources))
    r_idx = row_of[src]
    t_idx = raw_top1[r_idx]
    rev_gap = raw[r_idx, 0] - best_per_target[t_idx]

    low_margin = np.zeros(n, dtype=np.float64)
    low_margin[src] = (margin <= np.median(margin)).astype(np.float64)
    degree = np.maximum(np.bincount(receiver, minlength=n), 1)
    nbr_low_margin = np.bincount(receiver, weights=low_margin[sender], minlength=n) / degree

    comp_block = np.column_stack(
        [
            margin,
            x[src, 8],
            x[src, 6],
            (rev_gap >= -1e-12).astype(np.float64),
            rev_gap,
            np.log1p(popularity[t_idx]),
            np.exp(rev_gap / CANDIDATE_TEMPERATURE) / np.maximum(mass[t_idx], 1e-12),
            x[src, 12],
            x[src, 2],
            x[src, 13],
            x[t_idx, 14],
            x[t_idx, 12],
            nbr_low_margin[src],
        ]
    ).astype(np.float64)

    # Aspect 2: Prediction confidence from the backbone's decoded rankings
    psrc = np.asarray(pred_sources, dtype=np.int64)
    ptop = np.asarray(pred_top_targets, dtype=np.int64)
    pscore = np.asarray(pred_top_scores, dtype=np.float64)
    if set(psrc.tolist()) != set(src.tolist()):
        raise ValueError("Graph state and decoded predictions cover different source sets.")

    prow = {int(s): i for i, s in enumerate(psrc.tolist())}
    pidx = np.asarray([prow[int(s)] for s in src.tolist()], dtype=np.int64)
    s1 = pscore[pidx, 0]
    s2 = pscore[pidx, 1]
    top1_targets = ptop[pidx, 0]
    conf = s1 > 0.5

    flag_conf = np.zeros(n, dtype=np.float64)
    flag_conf[src[conf]] = 1.0
    flag_open = np.zeros(n, dtype=np.float64)
    flag_open[src[~conf]] = 1.0
    open_count = np.bincount(receiver, weights=flag_open[sender], minlength=n)

    conf_block = np.column_stack(
        [
            s1,
            s1 - s2,
            (top1_targets == t_idx).astype(np.float64),
            conf.astype(np.float64),
            (np.bincount(receiver, weights=flag_conf[sender], minlength=n) / degree)[src],
            (open_count / degree)[src],
            np.log1p(open_count[src]),
        ]
    ).astype(np.float64)

    # Aspect 3: Neighbourhood support from aligned and predicted counterparts
    known_arr = np.asarray(known_pairs, dtype=np.int64).reshape(-1, 2)
    adj = sp.csr_matrix((np.ones(len(receiver), dtype=np.float64), (receiver, sender)), shape=(n, n))
    adj.data[:] = 1.0
    align_mat = sp.csr_matrix(
        (
            np.r_[np.ones(len(known_arr), dtype=np.float64), pscore[:, 0]],
            (np.r_[known_arr[:, 0], psrc], np.r_[known_arr[:, 1], ptop[:, 0]]),
        ),
        shape=(n, n),
    )
    nbr_targets = (adj[src] @ align_mat).tocsr()
    total_support = np.asarray(nbr_targets.sum(axis=1)).ravel()
    c1 = np.asarray(nbr_targets.multiply(adj[ptop[pidx, 0]]).sum(axis=1)).ravel()
    c2 = np.asarray(nbr_targets.multiply(adj[ptop[pidx, 1]]).sum(axis=1)).ravel()
    denom = np.maximum(total_support, 1e-9)

    nbr_block = np.column_stack([c1 / denom, (c1 - c2) / denom, np.log1p(total_support)]).astype(np.float64)

    # Aspect 4: Scale-free within-pool percentile ranks
    base_23 = np.column_stack([comp_block, conf_block, nbr_block])
    base_names = COMPETITION_FEATURES + CONFIDENCE_FEATURES + NEIGHBOURHOOD_FEATURES
    col = {name: i for i, name in enumerate(base_names)}
    rank_block = np.column_stack(
        [_within_pool_percentile(base_23[:, col[name]]) for name in RANKED_BASE]
        + [_within_pool_percentile(-base_23[:, col["sink_top1"]])]
    ).astype(np.float64)

    F = np.column_stack([base_23, rank_block])
    if not np.isfinite(F).all():
        raise FloatingPointError("Non-finite values in extracted entity features.")
    return src.copy(), F, top1_targets.copy()
