"""Official Dual-AMN model components (Mao et al., SIGIR 2021)."""
from .duala import build_duala_models, predict_embeddings
from .utils import get_matrix, load_triples

__all__ = ["build_duala_models", "get_matrix", "load_triples", "predict_embeddings"]
