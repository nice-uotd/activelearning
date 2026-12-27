"""Knowledge graph dataset loading and active-learning seed splitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class KGDataset:
    """Undirected multi-relational knowledge graph pair with one-to-one alignment links."""

    name: str
    root: Path
    num_entities: int
    num_relations: int
    source_ids: np.ndarray
    target_ids: np.ndarray
    triples_1: np.ndarray
    triples_2: np.ndarray
    undirected_edges: np.ndarray
    reference_pairs: np.ndarray
    oracle: Dict[int, int]


def _read_id_list(path: Path) -> np.ndarray:
    ids = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            ids.append(int(line.split("\t", 1)[0]))
    return np.asarray(ids, dtype=np.int64)


def _read_pairs(path: Path) -> np.ndarray:
    pairs = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            left, right = line.split("\t")[:2]
            pairs.append((int(left), int(right)))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def _read_triples(path: Path) -> np.ndarray:
    triples = np.loadtxt(path, dtype=np.int64)
    return triples.reshape(-1, 3)


def _enforce_one_to_one(pairs: np.ndarray) -> np.ndarray:
    """Retain strictly one-to-one reference pairs."""
    src_counts: Dict[int, int] = {}
    tgt_counts: Dict[int, int] = {}
    unique_pairs = np.unique(pairs, axis=0)
    for s, t in unique_pairs.tolist():
        src_counts[s] = src_counts.get(s, 0) + 1
        tgt_counts[t] = tgt_counts.get(t, 0) + 1
    kept = [(s, t) for s, t in unique_pairs.tolist() if src_counts[s] == 1 and tgt_counts[t] == 1]
    return np.asarray(kept, dtype=np.int64).reshape(-1, 2)


def load_dataset(data_dir: Path) -> KGDataset:
    """Load a standard two-KG entity alignment dataset (DBP15K, SRPRS, OpenEA, DWY100K)."""
    root = Path(data_dir).resolve()
    ent_1 = _read_id_list(root / "ent_ids_1")
    ent_2 = _read_id_list(root / "ent_ids_2")
    triples_1 = _read_triples(root / "triples_1")
    triples_2 = _read_triples(root / "triples_2")

    pair_blocks = []
    if (root / "ill_ent_ids").exists():
        pair_blocks.append(_read_pairs(root / "ill_ent_ids"))
    elif (root / "ref_ent_ids").exists():
        pair_blocks.append(_read_pairs(root / "ref_ent_ids"))
        if (root / "sup_ent_ids").exists():
            pair_blocks.append(_read_pairs(root / "sup_ent_ids"))
    else:
        raise FileNotFoundError(f"Expected ill_ent_ids or ref_ent_ids in {root}")

    reference_pairs = _enforce_one_to_one(np.vstack(pair_blocks))

    all_triples = np.vstack([triples_1, triples_2])
    num_entities = int(max(ent_1.max(), ent_2.max(), all_triples[:, 0].max(), all_triples[:, 2].max())) + 1
    num_relations = int(all_triples[:, 1].max()) + 1

    raw_edges = all_triples[:, [0, 2]]
    undirected = np.unique(np.vstack([raw_edges, raw_edges[:, ::-1]]), axis=0)

    oracle = {int(s): int(t) for s, t in reference_pairs}
    return KGDataset(
        name=root.name,
        root=root,
        num_entities=num_entities,
        num_relations=num_relations,
        source_ids=ent_1,
        target_ids=ent_2,
        triples_1=triples_1,
        triples_2=triples_2,
        undirected_edges=undirected,
        reference_pairs=reference_pairs,
        oracle=oracle,
    )


def sample_initial_seeds(
    reference_pairs: np.ndarray,
    initial_ratio: float = 0.05,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Sample a reproducible initial seed alignment set."""
    rng = np.random.default_rng(seed)
    count = int(round(len(reference_pairs) * initial_ratio))
    chosen = rng.choice(len(reference_pairs), size=count, replace=False)
    pairs = [(int(reference_pairs[i, 0]), int(reference_pairs[i, 1])) for i in chosen]
    pairs.sort()
    return pairs


def split_unlabelled(
    dataset: KGDataset,
    known_pairs: Sequence[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted unlabelled source and target entity arrays for the current round."""
    known_src = {int(s) for s, _ in known_pairs}
    known_tgt = {int(t) for _, t in known_pairs}
    all_src = {int(s) for s, _ in dataset.reference_pairs}
    all_tgt = {int(t) for _, t in dataset.reference_pairs}
    left = np.asarray(sorted(all_src - known_src), dtype=np.int64)
    right = np.asarray(sorted(all_tgt - known_tgt), dtype=np.int64)
    return left, right
