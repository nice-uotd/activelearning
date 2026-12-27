"""Official PMF-MMEA multimodal backbone adapter."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from ..data import KGDataset
from ..decoding import csls_to_unit_scores, csls_topk
from . import BackboneOutput

REPO_ROOT = Path(__file__).resolve().parents[2]
PMF_ROOT = REPO_ROOT / "third_party" / "pmf_mmea"
NEVER_EVAL_EPOCH = 1_000_000

# Maps local dataset names to official PMF-MMEA CLI arguments and image paths
_PMF_DATASET_SPECS = {
    "dbp15k_zh_en": ("DBP15K", "zh_en", "DBP15K/zh_en", "pkls/zh_en_GA_id_img_feature_dict.pkl"),
    "dbp15k_ja_en": ("DBP15K", "ja_en", "DBP15K/ja_en", "pkls/ja_en_GA_id_img_feature_dict.pkl"),
    "dbp15k_fr_en": ("DBP15K", "fr_en", "DBP15K/fr_en", "pkls/fr_en_GA_id_img_feature_dict.pkl"),
    "openea_en_fr": ("OEA_EN_FR_15K_V1", "norm", "OpenEA/OEA_EN_FR_15K_V1", "OpenEA/pkl/OEA_EN_FR_15K_V1_id_img_feature_dict.pkl"),
    "openea_en_de": ("OEA_EN_DE_15K_V1", "norm", "OpenEA/OEA_EN_DE_15K_V1", "OpenEA/pkl/OEA_EN_DE_15K_V1_id_img_feature_dict.pkl"),
}

_RUNNER_SNIPPET = """
import os, sys
from datetime import datetime
import torch
from torch.utils.tensorboard import SummaryWriter

out_path = sys.argv.pop(1)
sys.path.insert(0, os.getcwd())
import main as pmf_main

cfg = pmf_main.cfg()
cfg.get_args()
cfgs = cfg.update_train_configs()
pmf_main.set_seed(cfgs.random_seed)
torch.multiprocessing.set_sharing_strategy("file_system")
logger = pmf_main.initialize_exp(cfgs)
logger_path = pmf_main.get_dump_path(cfgs)
cfgs.time_stamp = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
writer = SummaryWriter(log_dir=os.path.join(logger_path, "tensorboard", cfgs.time_stamp))
pmf_main.logger = logger
cfgs.device = torch.device(cfgs.device)

runner = pmf_main.Runner(cfgs, writer, logger, cfgs.rank)
runner.run()
writer.close()
if runner.best_model_wts is not None:
    raise SystemExit("Unexpected test checkpoint selection; --eval_epoch must exceed horizon.")
runner.model.eval()
with torch.no_grad():
    joint = runner.model.joint_emb_generat()["joint"]
torch.save(joint.float().cpu(), out_path)
"""


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


class PMFMMEABackbone:
    """Non-iterative PMF-MMEA backbone executing the official third_party/pmf_mmea Runner.

    Matches the official non-iterative protocol without surface names: 100 epochs with
    progressive modality freezing over the first 50 epochs, AdamW lr 1e-3, no intermediate
    test-set oracle selection (--eval_epoch > horizon), and CSLS k=3 decoding.
    """

    csls_k: int = 3

    def __init__(
        self,
        dataset: KGDataset,
        image_path: Optional[Path] = None,
        csls_k: int = 3,
    ) -> None:
        if image_path is None or not Path(image_path).exists():
            raise FileNotFoundError(
                "PMF-MMEA requires precomputed entity visual features (--image-path). "
                "See README.md for official download links."
            )
        key = dataset.name.lower()
        if key not in _PMF_DATASET_SPECS:
            raise ValueError(f"Unsupported PMF-MMEA dataset '{dataset.name}'. Supported: {sorted(_PMF_DATASET_SPECS)}")
        self.dataset = dataset
        self.image_path = Path(image_path).resolve()
        self.spec = _PMF_DATASET_SPECS[key]
        self.csls_k = csls_k

    def fit(
        self,
        known_pairs: Sequence[Tuple[int, int]],
        unlabelled_sources: np.ndarray,
        unlabelled_targets: np.ndarray,
        seed: int = 3408,
    ) -> BackboneOutput:
        import torch
        import torch.nn.functional as F

        choice, data_split, rel_data_dir, rel_img_path = self.spec
        with tempfile.TemporaryDirectory(prefix="lsr_pmf_") as tmp:
            tmp_root = Path(tmp)
            data_root = tmp_root / "mmkg"
            _link_or_copy(self.dataset.root, data_root / rel_data_dir)
            _link_or_copy(self.image_path, data_root / rel_img_path)

            manifest = tmp_root / "train_ill.tsv"
            pairs_sorted = sorted((int(s), int(t)) for s, t in known_pairs)
            manifest.write_text("".join(f"{s}\t{t}\n" for s, t in pairs_sorted), encoding="utf-8")

            emb_out = tmp_root / "joint_embedding.pt"
            runner_script = tmp_root / "run_pmf.py"
            runner_script.write_text(_RUNNER_SNIPPET, encoding="utf-8")

            cmd = [
                sys.executable,
                "-B",
                str(runner_script),
                str(emb_out),
                "--data_path",
                str(data_root),
                "--dump_path",
                str(tmp_root / "dump"),
                "--eval_epoch",
                str(NEVER_EVAL_EPOCH),
                "--model_name",
                "PMF",
                "--data_choice",
                choice,
                "--data_split",
                data_split,
                "--data_rate",
                "0.3",
                "--semi_learn_step",
                "5",
                "--il",
                "0",
                "--lr",
                "0.001",
                "--save_model",
                "0",
                "--csls",
                "--csls_k",
                str(self.csls_k),
                "--exp_name",
                "lsr_active_pmf",
                "--exp_id",
                f"{self.dataset.name}_{seed}",
                "--use_surface",
                "0",
                "--cross_modal",
                "1",
                "--freeze",
                "1",
                "--enable_sota",
                "--random_seed_override",
                str(seed),
                "--train_ill_path",
                str(manifest),
            ]
            subprocess.run(cmd, cwd=str(PMF_ROOT), check=True)
            joint = torch.load(emb_out, map_location="cpu")
            embeddings = F.normalize(joint.float(), dim=-1).numpy()

        left = np.asarray(unlabelled_sources, dtype=np.int64)
        right = np.asarray(unlabelled_targets, dtype=np.int64)
        top_targets, csls_vals = csls_topk(embeddings, left, right, csls_k=self.csls_k, top_k=10)
        return BackboneOutput(
            embeddings=embeddings,
            pred_sources=left.copy(),
            pred_top_targets=top_targets,
            pred_top_scores=csls_to_unit_scores(csls_vals),
        )
