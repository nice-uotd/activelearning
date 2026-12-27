"""Alignment backbone interface and adapters for all five official backbones."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence, Tuple

import numpy as np

from ..data import KGDataset


@dataclass(frozen=True)
class BackboneOutput:
    """Standardised output returned by any entity alignment backbone."""

    embeddings: np.ndarray
    pred_sources: np.ndarray
    pred_top_targets: np.ndarray
    pred_top_scores: np.ndarray


class AlignmentBackbone(Protocol):
    """Minimal contract required to plug an entity alignment backbone into LSR-Active."""

    def fit(
        self,
        known_pairs: Sequence[Tuple[int, int]],
        unlabelled_sources: np.ndarray,
        unlabelled_targets: np.ndarray,
        seed: int = 42,
    ) -> BackboneOutput:
        """Fit on labelled seed pairs and return entity embeddings and decoded rankings."""
        ...


from .dual_amn import DualAMNBackbone  # noqa: E402
from .eva import EVABackbone  # noqa: E402
from .lightea import LightEABackbone  # noqa: E402
from .meaformer import MEAformerBackbone  # noqa: E402
from .pmf_mmea import PMFMMEABackbone  # noqa: E402

BACKBONE_NAMES = ("lightea", "dual_amn", "eva", "meaformer", "pmf_mmea")


def create_backbone(
    name: str,
    dataset: KGDataset,
    *,
    image_path: Optional[Path] = None,
    epochs: Optional[int] = None,
    ent_dim: int = 1024,
    rel_dim: int = 512,
    top_k: int = 500,
    use_gpu: bool = True,
):
    """Instantiate one of the five official entity alignment backbones by name."""
    key = name.lower()
    if key == "lightea":
        return LightEABackbone(
            dataset,
            ent_dim=ent_dim,
            rel_dim=rel_dim,
            top_k=top_k,
            use_gpu=use_gpu,
        )
    if key == "dual_amn":
        return DualAMNBackbone(dataset, epochs=20 if epochs is None else epochs)
    if key == "eva":
        return EVABackbone(
            dataset,
            image_path=image_path,
            epochs=500 if epochs is None else epochs,
            use_gpu=use_gpu,
        )
    if key == "meaformer":
        return MEAformerBackbone(
            dataset,
            image_path=image_path,
            epochs=epochs,
            use_gpu=use_gpu,
        )
    if key == "pmf_mmea":
        return PMFMMEABackbone(dataset, image_path=image_path)
    raise ValueError(f"Unknown backbone '{name}'. Choose from: {BACKBONE_NAMES}")


__all__ = [
    "AlignmentBackbone",
    "BACKBONE_NAMES",
    "BackboneOutput",
    "DualAMNBackbone",
    "EVABackbone",
    "LightEABackbone",
    "MEAformerBackbone",
    "PMFMMEABackbone",
    "create_backbone",
]
