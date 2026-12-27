"""Official MEAformer multimodal backbone adapter (Chen et al., ACM MM 2023)."""

import logging
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence, Tuple

import numpy as np

from ..data import KGDataset
from ..decoding import csls_to_unit_scores, csls_topk
from . import BackboneOutput

REPO_ROOT = Path(__file__).resolve().parents[2]
MEAFORMER_ROOT = REPO_ROOT / "third_party" / "meaformer"


def _default_meaformer_args(batch_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_units="300,300,300",
        heads="2,2",
        dropout=0.0,
        attn_dropout=0.0,
        instance_normalization=False,
        structure_encoder="gat",
        attr_dim=300,
        img_dim=300,
        name_dim=300,
        char_dim=300,
        use_project_head=False,
        w_gcn=True,
        w_img=True,
        w_rel=True,
        w_attr=True,
        w_name=False,
        w_char=False,
        inner_view_num=4,
        with_weight=1,
        hidden_size=300,
        intermediate_size=400,
        num_attention_heads=1,
        num_hidden_layers=1,
        use_intermediate=1,
        tau=0.1,
        ab_weight=0.5,
        replay=0,
        neg_cross_kg=0,
        batch_size=batch_size,
        use_awl=False,
    )


class MEAformerBackbone:
    """Non-iterative MEAformer backbone using official third_party/meaformer modules.

    Matches the official non-iterative setting without surface names: 250 epochs on DBP15K
    and 500 epochs on OpenEA, AdamW lr 5e-4, weight decay 1e-4, cosine schedule with 15%
    warmup, batch size 3500, and CSLS k=3 decoding.
    """

    csls_k: int = 3

    def __init__(
        self,
        dataset: KGDataset,
        image_path: Optional[Path] = None,
        epochs: Optional[int] = None,
        batch_size: int = 3500,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        csls_k: int = 3,
        use_gpu: bool = True,
    ) -> None:
        if image_path is None or not Path(image_path).exists():
            raise FileNotFoundError(
                "MEAformer requires precomputed entity visual features (--image-path). "
                "See README.md for official download links."
            )
        self.dataset = dataset
        self.image_path = Path(image_path).resolve()
        if epochs is None:
            self.epochs = 250 if "dbp" in dataset.name.lower() else 500
        else:
            self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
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
        import torch.nn.functional as F
        from torch.utils.data import DataLoader
        from transformers import get_cosine_schedule_with_warmup

        if str(MEAFORMER_ROOT) not in sys.path:
            sys.path.insert(0, str(MEAFORMER_ROOT))
        from model import MEAformer
        from src.data import load_attr, load_img, load_relation, read_raw_data
        from src.utils import get_adjr

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = torch.device("cuda" if self.use_gpu and torch.cuda.is_available() else "cpu")
        split_dir = self.dataset.root
        ent2id, _, triples, _, _, _ = read_raw_data(str(split_dir), [1, 2])
        ent_num = len(ent2id)
        logger = logging.getLogger("lsr_active.meaformer")

        kgs = {
            "ent_num": ent_num,
            "images_list": load_img(logger, ent_num, str(self.image_path)),
            "rel_features": load_relation(ent_num, triples, 1000),
            "att_features": load_attr(
                [str(split_dir / "training_attrs_1"), str(split_dir / "training_attrs_2")],
                ent_num,
                ent2id,
                1000,
            ),
            "name_features": None,
            "char_features": None,
            "input_idx": torch.arange(ent_num, dtype=torch.long),
            "adj": get_adjr(ent_num, triples, norm=True),
        }

        model_args = _default_meaformer_args(self.batch_size)
        model = MEAformer(kgs, model_args).to(device)
        model.train()

        train_array = np.asarray(sorted((int(s), int(t)) for s, t in known_pairs), dtype=np.int64)
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            train_array,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            generator=generator,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay, eps=1e-8)
        total_steps = max(self.epochs * len(loader), 1)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.15),
            num_training_steps=total_steps,
        )

        for _ in range(self.epochs):
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model(batch.numpy())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite MEAformer training loss: {loss.item()}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

        model.eval()
        with torch.no_grad():
            joint = model.joint_emb_generat(only_joint=True)
            embeddings = F.normalize(joint.float(), dim=-1).cpu().numpy()

        left = np.asarray(unlabelled_sources, dtype=np.int64)
        right = np.asarray(unlabelled_targets, dtype=np.int64)
        top_targets, csls_vals = csls_topk(embeddings, left, right, csls_k=self.csls_k, top_k=10)
        return BackboneOutput(
            embeddings=embeddings,
            pred_sources=left.copy(),
            pred_top_targets=top_targets,
            pred_top_scores=csls_to_unit_scores(csls_vals),
        )
