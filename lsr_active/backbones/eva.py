"""Official EVA multimodal backbone adapter (Liu et al., AAAI 2021)."""

import math
import random
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from ..data import KGDataset
from ..decoding import csls_to_unit_scores, csls_topk
from . import BackboneOutput

REPO_ROOT = Path(__file__).resolve().parents[2]
EVA_SRC = REPO_ROOT / "third_party" / "eva" / "src"


def _load_attr_capped(files: Sequence[str], num_entities: int, ent2id: dict, top_a: int = 1000) -> np.ndarray:
    """Official EVA attribute loader with cap top_a = min(1000, distinct attributes)."""
    counts = {}
    for fn in files:
        with open(fn, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if parts[0] not in ent2id:
                    continue
                for attr in parts[1:]:
                    counts[attr] = counts.get(attr, 0) + 1
    ranked = sorted(counts.keys(), key=counts.get, reverse=True)
    width = min(top_a, len(ranked))
    attr2id = {k: i for i, k in enumerate(ranked[:width])}
    matrix = np.zeros((num_entities, width), dtype=np.float32)
    for fn in files:
        with open(fn, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if parts[0] in ent2id:
                    row = ent2id[parts[0]]
                    for attr in parts[1:]:
                        col = attr2id.get(attr)
                        if col is not None:
                            matrix[row, col] = 1.0
    return matrix


class EVABackbone:
    """Non-iterative EVA multimodal backbone using official third_party/eva modules.

    Matches the official non-iterative recipe without surface names: 500 epochs, AdamW
    lr 5e-4, batch size 7500, GCN 400-400-200, image/attribute/relation linear encoders,
    NCA losses per modality and on the weighted joint embedding, and CSLS k=3 decoding.
    """

    csls_k: int = 3

    def __init__(
        self,
        dataset: KGDataset,
        image_path: Optional[Path] = None,
        epochs: int = 500,
        lr: float = 5e-4,
        batch_size: int = 7500,
        hidden_units: Tuple[int, int, int] = (400, 400, 200),
        dropout: float = 0.0,
        csls_k: int = 3,
        use_gpu: bool = True,
    ) -> None:
        if image_path is None or not Path(image_path).exists():
            raise FileNotFoundError(
                "EVA requires precomputed entity visual features (--image-path). "
                "See README.md for official download links."
            )
        self.dataset = dataset
        self.image_path = Path(image_path).resolve()
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.csls_k = csls_k
        self.use_gpu = use_gpu

    def fit(
        self,
        known_pairs: Sequence[Tuple[int, int]],
        unlabelled_sources: np.ndarray,
        unlabelled_targets: np.ndarray,
        seed: int = 42,
    ) -> BackboneOutput:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torch.optim as optim

        if str(EVA_SRC) not in sys.path:
            sys.path.insert(0, str(EVA_SRC))
        import Load as eva_load
        import models as eva_models
        import utils as eva_utils

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = torch.device("cuda" if self.use_gpu and torch.cuda.is_available() else "cpu")
        split_dir = self.dataset.root
        ent2id, ills, triples, _, _, _ = eva_utils.read_raw_data(str(split_dir), [1, 2])
        ent_num = len(ent2id)
        np.random.shuffle(list(ills))

        img_features = F.normalize(torch.as_tensor(eva_load.load_img(ent_num, str(self.image_path)), dtype=torch.float32, device=device))
        rel_features = torch.as_tensor(eva_load.load_relation(ent_num, triples, 1000), dtype=torch.float32, device=device)
        att_features = torch.as_tensor(
            _load_attr_capped(
                [str(split_dir / "training_attrs_1"), str(split_dir / "training_attrs_2")],
                ent_num,
                ent2id,
                1000,
            ),
            dtype=torch.float32,
            device=device,
        )

        weight_raw = torch.tensor([1.0, 1.0, 1.0, 1.0], requires_grad=True, device=device)
        rel_fc = nn.Linear(rel_features.shape[1], 100).to(device)
        att_fc = nn.Linear(att_features.shape[1], 100).to(device)
        img_fc = nn.Linear(img_features.shape[1], 200).to(device)

        u0, u1, u2 = self.hidden_units
        entity_emb = nn.Embedding(ent_num, u0)
        nn.init.normal_(entity_emb.weight, std=1.0 / math.sqrt(ent_num))
        entity_emb = entity_emb.to(device)
        input_idx = torch.arange(ent_num, dtype=torch.long, device=device)
        adj = eva_utils.get_adjr(ent_num, triples, norm=True).to(device)
        gcn = eva_models.GCN(u0, u1, u2, dropout=self.dropout).to(device)

        params = [
            {
                "params": list(gcn.parameters())
                + list(img_fc.parameters())
                + list(rel_fc.parameters())
                + list(att_fc.parameters())
                + [entity_emb.weight, weight_raw]
            }
        ]
        optimizer = optim.AdamW(params, lr=self.lr)
        criterion_gcn = eva_models.NCA_loss(alpha=5, beta=10, ep=0.0)
        criterion_rel = eva_models.NCA_loss(alpha=15, beta=10, ep=0.0)
        criterion_att = eva_models.NCA_loss(alpha=15, beta=10, ep=0.0)
        criterion_img = eva_models.NCA_loss(alpha=15, beta=10, ep=0.0)

        train_ill = np.asarray(sorted((int(s), int(t)) for s, t in known_pairs), dtype=np.int32)
        for _ in range(self.epochs):
            gcn.train()
            img_fc.train()
            rel_fc.train()
            att_fc.train()
            optimizer.zero_grad()

            gph_emb = gcn(entity_emb(input_idx), adj)
            img_emb = img_fc(img_features)
            rel_emb = rel_fc(rel_features)
            att_emb = att_fc(att_features)

            np.random.shuffle(train_ill)
            for start in range(0, len(train_ill), self.batch_size):
                w_norm = F.softmax(weight_raw, dim=0)
                joint_emb = torch.cat(
                    [
                        w_norm[0] * F.normalize(img_emb).detach(),
                        w_norm[1] * F.normalize(att_emb).detach(),
                        w_norm[2] * F.normalize(rel_emb).detach(),
                        w_norm[3] * F.normalize(gph_emb).detach(),
                    ],
                    dim=1,
                )
                batch = train_ill[start : start + self.batch_size]
                loss = (
                    criterion_img(joint_emb, batch, [], device=device)
                    + criterion_att(att_emb, batch, [], device=device)
                    + criterion_rel(rel_emb, batch, [], device=device)
                    + criterion_gcn(gph_emb, batch, [], device=device)
                    + criterion_img(img_emb, batch, [], device=device)
                )
                loss.backward(retain_graph=True)
            optimizer.step()

        with torch.no_grad():
            gcn.eval()
            img_fc.eval()
            rel_fc.eval()
            att_fc.eval()
            w_norm = F.softmax(weight_raw, dim=0)
            joint = torch.cat(
                [
                    w_norm[0] * F.normalize(img_fc(img_features)),
                    w_norm[1] * F.normalize(att_fc(att_features)),
                    w_norm[2] * F.normalize(rel_fc(rel_features)),
                    w_norm[3] * F.normalize(gcn(entity_emb(input_idx), adj)),
                ],
                dim=1,
            )
            embeddings = F.normalize(joint).float().cpu().numpy()

        left = np.asarray(unlabelled_sources, dtype=np.int64)
        right = np.asarray(unlabelled_targets, dtype=np.int64)
        top_targets, csls_vals = csls_topk(embeddings, left, right, csls_k=self.csls_k, top_k=10)
        return BackboneOutput(
            embeddings=embeddings,
            pred_sources=left.copy(),
            pred_top_targets=top_targets,
            pred_top_scores=csls_to_unit_scores(csls_vals),
        )
