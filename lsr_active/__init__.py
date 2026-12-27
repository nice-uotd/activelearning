"""LSR-Active: Learned Spillover Gains and Query Rescoring for Batch Active Entity Alignment."""

from .backbones import (
    BACKBONE_NAMES,
    AlignmentBackbone,
    BackboneOutput,
    DualAMNBackbone,
    EVABackbone,
    LightEABackbone,
    MEAformerBackbone,
    PMFMMEABackbone,
    create_backbone,
)
from .data import KGDataset, load_dataset, sample_initial_seeds, split_unlabelled
from .decoding import csls_gold_ranks, csls_to_unit_scores, csls_topk, evaluate_csls, evaluate_rankings
from .error_model import (
    FOLDS,
    L2_GRID,
    assign_folds,
    load_error_model,
    predict_error_risk,
    save_error_model,
    train_error_model,
)
from .features import FEATURE_NAMES, extract_features
from .graph_state import build_graph_state
from .spillover import (
    CHANNELS,
    PropagationState,
    build_intervention_rows,
    load_spillover_model,
    save_spillover_model,
    select_batch,
    spillover_scores,
    train_spillover_model,
)

__all__ = [
    "AlignmentBackbone",
    "BACKBONE_NAMES",
    "BackboneOutput",
    "CHANNELS",
    "DualAMNBackbone",
    "EVABackbone",
    "FEATURE_NAMES",
    "FOLDS",
    "KGDataset",
    "L2_GRID",
    "LightEABackbone",
    "MEAformerBackbone",
    "PMFMMEABackbone",
    "PropagationState",
    "assign_folds",
    "build_graph_state",
    "build_intervention_rows",
    "create_backbone",
    "csls_gold_ranks",
    "csls_to_unit_scores",
    "csls_topk",
    "evaluate_csls",
    "evaluate_rankings",
    "extract_features",
    "load_dataset",
    "load_error_model",
    "load_spillover_model",
    "predict_error_risk",
    "sample_initial_seeds",
    "save_error_model",
    "save_spillover_model",
    "select_batch",
    "spillover_scores",
    "split_unlabelled",
    "train_error_model",
    "train_spillover_model",
]
