"""Official Dual-AMN backbone adapter (Mao et al., SIGIR 2021)."""

import os
import random
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from ..data import KGDataset
from ..decoding import csls_to_unit_scores, csls_topk
from . import BackboneOutput

REPO_ROOT = Path(__file__).resolve().parents[2]


class DualAMNBackbone:
    """Non-iterative Dual-AMN backbone using official architecture and hyperparameters.

    Configuration matches the official non-iterative setting: node/relation hidden width 128,
    depth 2, dropout 0.3, gamma 1.0, RMSprop lr 0.005, batch size 1024, 20 epochs, and CSLS
    decoding with k=10.
    """

    csls_k: int = 10

    def __init__(
        self,
        dataset: KGDataset,
        epochs: int = 20,
        batch_size: int = 1024,
        node_hidden: int = 128,
        rel_hidden: int = 128,
        depth: int = 2,
        dropout_rate: float = 0.3,
        gamma: float = 1.0,
        lr: float = 0.005,
        csls_k: int = 10,
    ) -> None:
        self.dataset = dataset
        self.epochs = epochs
        self.batch_size = batch_size
        self.node_hidden = node_hidden
        self.rel_hidden = rel_hidden
        self.depth = depth
        self.dropout_rate = dropout_rate
        self.gamma = gamma
        self.lr = lr
        self.csls_k = csls_k
        self._prepare_graph()

    def _prepare_graph(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from third_party.dual_amn.utils import get_matrix, load_triples

        ent1, rel1, tri1 = load_triples(str(self.dataset.root / "triples_1"))
        ent2, rel2, tri2 = load_triples(str(self.dataset.root / "triples_2"))
        adj_matrix, r_index, r_val, adj_features, rel_features = get_matrix(
            tri1 + tri2, ent1 | ent2, rel1 | rel2
        )
        self._adj_edges = np.stack(adj_matrix.nonzero(), axis=1)
        self._r_index = np.asarray(r_index, dtype=np.int64)
        self._r_val = np.asarray(r_val, dtype=np.float32)
        self._rel_matrix = np.stack(rel_features.nonzero(), axis=1)
        self._ent_matrix = np.stack(adj_features.nonzero(), axis=1)
        self._node_size = int(adj_features.shape[0])
        self._rel_size = int(rel_features.shape[1])

    def fit(
        self,
        known_pairs: Sequence[Tuple[int, int]],
        unlabelled_sources: np.ndarray,
        unlabelled_targets: np.ndarray,
        seed: int = 12306,
    ) -> BackboneOutput:
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from third_party.dual_amn.duala import build_duala_models, predict_embeddings

        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        train_model, feature_model = build_duala_models(
            node_size=self._node_size,
            rel_size=self._rel_size,
            triple_size=len(self._adj_edges),
            node_hidden=self.node_hidden,
            rel_hidden=self.rel_hidden,
            dropout_rate=self.dropout_rate,
            gamma=self.gamma,
            lr=self.lr,
            depth=self.depth,
        )

        train_pair = np.asarray(sorted((int(s), int(t)) for s, t in known_pairs), dtype=np.int32)
        for _ in range(self.epochs):
            np.random.shuffle(train_pair)
            for start in range(0, len(train_pair), self.batch_size):
                batch = train_pair[start : start + self.batch_size]
                if len(batch) == 0:
                    continue
                inputs = [
                    np.expand_dims(x, axis=0)
                    for x in (
                        self._adj_edges,
                        self._r_index,
                        self._r_val,
                        self._rel_matrix,
                        self._ent_matrix,
                        batch,
                    )
                ]
                train_model.train_on_batch(inputs)

        embeddings = np.asarray(
            predict_embeddings(
                feature_model,
                adj_edges=self._adj_edges,
                r_index=self._r_index,
                r_val=self._r_val,
                rel_matrix=self._rel_matrix,
                ent_matrix=self._ent_matrix,
            ),
            dtype=np.float32,
        )
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=-1, keepdims=True) + 1e-5)

        left = np.asarray(unlabelled_sources, dtype=np.int64)
        right = np.asarray(unlabelled_targets, dtype=np.int64)
        top_targets, csls_vals = csls_topk(embeddings, left, right, csls_k=self.csls_k, top_k=10)
        return BackboneOutput(
            embeddings=embeddings,
            pred_sources=left.copy(),
            pred_top_targets=top_targets,
            pred_top_scores=csls_to_unit_scores(csls_vals),
        )
