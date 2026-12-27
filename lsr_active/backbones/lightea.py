"""Single-round LightEA backbone implemented with NumPy/SciPy (optional PyTorch GPU)."""

import os
from typing import Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from ..data import KGDataset
from . import BackboneOutput


def _l2_normalise(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _topk_cosine(
    left_emb: np.ndarray,
    right_emb: np.ndarray,
    k: int,
    chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact top-k inner-product neighbours on L2-normalised embeddings."""
    n_left, n_right = len(left_emb), len(right_emb)
    k = min(k, n_right)
    out_idx = np.empty((n_left, k), dtype=np.int64)
    out_sim = np.empty((n_left, k), dtype=np.float32)

    for start in range(0, n_left, chunk_size):
        end = min(start + chunk_size, n_left)
        sims = left_emb[start:end] @ right_emb.T
        if k < n_right:
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(n_right, dtype=np.int64), sims.shape)
        rows = np.arange(end - start)[:, None]
        vals = sims[rows, part]
        order = np.argsort(-vals, axis=1)
        out_idx[start:end] = part[rows, order]
        out_sim[start:end] = vals[rows, order]
    return out_idx, out_sim


def sparse_sinkhorn_decode(
    embeddings: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    top_k: int = 500,
    iterations: int = 15,
    temperature: float = 0.02,
    chunk_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sparse Sinkhorn decoding matching official LightEA (top-k candidates, 15 iterations)."""
    left_emb = _l2_normalise(np.ascontiguousarray(embeddings[left], dtype=np.float32))
    right_emb = _l2_normalise(np.ascontiguousarray(embeddings[right], dtype=np.float32))
    n_left, n_right = len(left), len(right)
    k = min(top_k, n_right)

    col_idx, sims = _topk_cosine(left_emb, right_emb, k=k, chunk_size=chunk_size)

    # Global shift leaves Sinkhorn fixed point invariant while avoiding floating-point overflow
    shift = float(sims.max()) if sims.size else 0.0
    vals = np.exp((sims.astype(np.float64) - shift) / temperature).ravel()
    col_flat = col_idx.ravel()

    for _ in range(iterations):
        row_sums = np.maximum(vals.reshape(n_left, k).sum(axis=1), 1e-30)
        vals /= np.repeat(row_sums, k)
        col_sums = np.maximum(np.bincount(col_flat, weights=vals, minlength=n_right), 1e-30)
        vals /= col_sums[col_flat]

    scores = vals.reshape(n_left, k).astype(np.float32)
    order = np.argsort(-scores, axis=1)
    rows = np.arange(n_left)[:, None]
    sorted_cols = col_idx[rows, order]
    sorted_scores = scores[rows, order]
    return np.asarray(right, dtype=np.int64)[sorted_cols], sorted_scores


class LightEABackbone:
    """Non-iterative single-round LightEA label-propagation backbone.

    Matches the official non-iterative LightEA configuration: one propagation round,
    depth 2 entity/relation message passing, 512 relation-weighted heads of width 16,
    and 15-iteration sparse Sinkhorn decoding over the top-500 cosine candidates.
    """

    def __init__(
        self,
        dataset: KGDataset,
        ent_dim: int = 1024,
        depth: int = 2,
        rel_dim: int = 512,
        mini_dim: int = 16,
        top_k: int = 500,
        sinkhorn_iters: int = 15,
        sinkhorn_temp: float = 0.02,
        head_batch: int = 32,
        use_gpu: bool = True,
    ) -> None:
        self.dataset = dataset
        self.ent_dim = ent_dim
        self.depth = depth
        self.rel_dim = rel_dim
        self.mini_dim = mini_dim
        self.top_k = top_k
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_temp = sinkhorn_temp
        self.head_batch = head_batch
        self._build_operators()

        self._torch = None
        if use_gpu and os.environ.get("LSR_ACTIVE_GPU", "1") != "0":
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
            except Exception:
                self._torch = None

    def _build_operators(self) -> None:
        raw = np.vstack([self.dataset.triples_1, self.dataset.triples_2])
        fwd = np.column_stack([raw[:, 0], raw[:, 2], 2 * raw[:, 1]])
        bwd = np.column_stack([raw[:, 2], raw[:, 0], 2 * raw[:, 1] + 1])
        triples = np.unique(np.vstack([fwd, bwd]), axis=0)

        n_nodes = max(self.dataset.num_entities, int(triples[:, :2].max()) + 1)
        n_rels = int(triples[:, 2].max()) + 1
        self.node_size = n_nodes
        self.rel_size = n_rels

        # Entity-entity multi-edge adjacency plus self-loop degree counts
        diag = np.bincount(triples[:, 0], minlength=n_nodes) + np.bincount(triples[:, 1], minlength=n_nodes)
        ent_pairs, pair_inv, pair_counts = np.unique(
            triples[:, :2], axis=0, return_inverse=True, return_counts=True
        )
        rows = np.r_[np.arange(n_nodes, dtype=np.int64), ent_pairs[:, 0]]
        cols = np.r_[np.arange(n_nodes, dtype=np.int64), ent_pairs[:, 1]]
        vals = np.r_[diag.astype(np.float32), pair_counts.astype(np.float32)]
        self.ent_ent = sp.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))

        # Unique (relation, head) and (tail, relation) incidence matrices
        rel_ent_pairs = np.unique(triples[:, [2, 0]], axis=0)
        ent_rel_pairs = np.unique(triples[:, [1, 2]], axis=0)
        self.rel_ent = sp.csr_matrix(
            (np.ones(len(rel_ent_pairs), dtype=np.float32), (rel_ent_pairs[:, 0], rel_ent_pairs[:, 1])),
            shape=(n_rels, n_nodes),
        )
        self.ent_rel = sp.csr_matrix(
            (np.ones(len(ent_rel_pairs), dtype=np.float32), (ent_rel_pairs[:, 0], ent_rel_pairs[:, 1])),
            shape=(n_nodes, n_rels),
        )

        # Unique (pair_index, relation) mapping for multi-head edge weighting
        pair_rel = np.unique(np.column_stack([pair_inv, triples[:, 2]]), axis=0)
        self.pair_rel = sp.csr_matrix(
            (np.ones(len(pair_rel), dtype=np.float32), (pair_rel[:, 0], pair_rel[:, 1])),
            shape=(len(ent_pairs), n_rels),
        )

        # Precompute CSR topology of ent_pairs so per-head weights update in O(nnz)
        # Offset indices by +1 so entry 0 is never dropped as an implicit sparse zero.
        template = sp.csr_matrix(
            (np.arange(1, len(ent_pairs) + 1, dtype=np.int64), (ent_pairs[:, 0], ent_pairs[:, 1])),
            shape=(n_nodes, n_nodes),
        )
        self._head_perm = template.data.astype(np.int64) - 1
        self._head_indptr = template.indptr
        self._head_indices = template.indices

    def _compute_embeddings(self, known_pairs: np.ndarray, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)

        seed_vecs = _l2_normalise(rng.standard_normal((len(known_pairs), self.ent_dim)).astype(np.float32))
        ent_feat = np.zeros((self.node_size, self.ent_dim), dtype=np.float32)
        ent_feat[known_pairs[:, 0]] = seed_vecs
        ent_feat[known_pairs[:, 1]] = seed_vecs
        rel_feat = np.zeros((self.rel_size, self.ent_dim), dtype=np.float32)

        ent_views = [ent_feat]
        rel_views = [rel_feat]
        for _ in range(self.depth):
            new_rel = _l2_normalise(self.rel_ent @ ent_feat)
            new_ent = _l2_normalise((self.ent_ent @ ent_feat) + (self.ent_rel @ rel_feat))
            ent_feat, rel_feat = new_ent, new_rel
            ent_views.append(ent_feat)
            rel_views.append(rel_feat)

        ent_cat = _l2_normalise(np.concatenate(ent_views, axis=1))
        rel_cat = _l2_normalise(np.concatenate(rel_views, axis=1))

        rel_proj = _l2_normalise(rng.standard_normal((rel_cat.shape[1], self.rel_dim)).astype(np.float32))
        rel_emb = rel_cat @ rel_proj
        edge_weights = (self.pair_rel @ rel_emb).astype(np.float32)[self._head_perm]

        out = np.empty((self.node_size, self.rel_dim * self.mini_dim), dtype=np.float32)
        if self._torch is not None:
            torch = self._torch
            ent_t = torch.from_numpy(ent_cat).to("cuda")
            indptr_t = torch.from_numpy(self._head_indptr.astype(np.int64)).to("cuda")
            indices_t = torch.from_numpy(self._head_indices.astype(np.int64)).to("cuda")
            for start in range(0, self.rel_dim, self.head_batch):
                stop = min(start + self.head_batch, self.rel_dim)
                count = stop - start
                proj_np = _l2_normalise(
                    rng.standard_normal((ent_cat.shape[1], count * self.mini_dim)).astype(np.float32)
                )
                projected = ent_t @ torch.from_numpy(proj_np).to("cuda")
                for offset, head in enumerate(range(start, stop)):
                    w_t = torch.from_numpy(np.ascontiguousarray(edge_weights[:, head])).to("cuda")
                    sp_mat = torch.sparse_csr_tensor(
                        indptr_t, indices_t, w_t, size=(self.node_size, self.node_size), device="cuda"
                    )
                    sub = projected[:, offset * self.mini_dim : (offset + 1) * self.mini_dim]
                    block = torch.sparse.mm(sp_mat, sub)
                    out[:, head * self.mini_dim : (head + 1) * self.mini_dim] = block.cpu().numpy()
        else:
            head_mat = sp.csr_matrix(
                (np.empty(len(self._head_perm), dtype=np.float32), self._head_indices, self._head_indptr),
                shape=(self.node_size, self.node_size),
            )
            for start in range(0, self.rel_dim, self.head_batch):
                stop = min(start + self.head_batch, self.rel_dim)
                count = stop - start
                proj = _l2_normalise(
                    rng.standard_normal((ent_cat.shape[1], count * self.mini_dim)).astype(np.float32)
                )
                projected = ent_cat @ proj
                for offset, head in enumerate(range(start, stop)):
                    head_mat.data = edge_weights[:, head]
                    sub = projected[:, offset * self.mini_dim : (offset + 1) * self.mini_dim]
                    out[:, head * self.mini_dim : (head + 1) * self.mini_dim] = head_mat @ sub

        return _l2_normalise(out)

    def fit(
        self,
        known_pairs: Sequence[Tuple[int, int]],
        unlabelled_sources: np.ndarray,
        unlabelled_targets: np.ndarray,
        seed: int = 42,
    ) -> BackboneOutput:
        pairs = np.asarray(sorted((int(s), int(t)) for s, t in known_pairs), dtype=np.int64).reshape(-1, 2)
        if len(pairs) == 0:
            raise ValueError("LightEA requires at least one known alignment pair.")
        left = np.asarray(unlabelled_sources, dtype=np.int64)
        right = np.asarray(unlabelled_targets, dtype=np.int64)

        embeddings = self._compute_embeddings(pairs, seed=seed)
        top_targets, top_scores = sparse_sinkhorn_decode(
            embeddings,
            left,
            right,
            top_k=self.top_k,
            iterations=self.sinkhorn_iters,
            temperature=self.sinkhorn_temp,
        )
        return BackboneOutput(
            embeddings=embeddings,
            pred_sources=left.copy(),
            pred_top_targets=top_targets,
            pred_top_scores=top_scores,
        )
