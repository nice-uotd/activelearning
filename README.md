# LSR-Active: Learned Spillover Gains and Query Rescoring for Batch Active Entity Alignment

Official anonymous implementation of **LSR-Active**, a batch active learning framework for knowledge graph entity alignment that combines:

1. **Out-of-fit error risk prediction $P(u)$** trained over 28 scale-free entity features via five-fold cross-fitting and nested cross-validation.
2. **Multi-channel spillover modelling $H_r(s)$** across 1-hop adjacency, 2-hop adjacency, and shared-target competition channels, learned by reusing the exact same five cross-fit refits as label-restoration interventions with leave-one-fold-out (LOFO) calibration of $\beta \in [0, 1]$.
3. **Sequential batch query rescoring** that updates receiver residual risks after each selected query to avoid overlapping indirect fixes, while supporting zero-refit **frozen transfer** across datasets and alignment backbones.

This repository includes the core LSR-Active framework, **all seven 15K benchmark datasets** (graph triples, entity IDs, alignment pairs, and entity attributes), **all five official alignment backbones** under `third_party/` with unified adapters, and the **five pre-trained frozen 25% DBP15K ZH-EN selectors**.

---

## Repository Structure

```text
LSR-Active/
├── lsr_active/
│   ├── __init__.py          # Public package exports
│   ├── data.py              # Standard two-KG dataset loader and seed splitter
│   ├── graph_state.py       # Graph statistics and top-5 cosine candidate weights K
│   ├── features.py          # 28-dimensional scale-free entity feature extractor
│   ├── error_model.py       # 5-fold cross-fit error risk predictor P(u)
│   ├── spillover.py         # 3-channel sparse operators, OLS fit, LOFO beta, sequential rescoring
│   ├── decoding.py          # Blockwise CSLS decoding and exact Hits@1 / Hits@10 / MRR metrics
│   └── backbones/
│       ├── __init__.py      # Backbone registry (create_backbone) and protocol
│       ├── lightea.py       # Single-round LightEA backbone + sparse Sinkhorn
│       ├── dual_amn.py      # Official Dual-AMN adapter (20 epochs, CSLS k=10)
│       ├── eva.py           # Official EVA adapter (500 epochs, AdamW, CSLS k=3)
│       ├── meaformer.py     # Official MEAformer adapter (250/500 epochs, cosine LR, CSLS k=3)
│       └── pmf_mmea.py      # Official PMF-MMEA adapter (100 epochs / 50 freeze, CSLS k=3)
├── third_party/             # Official upstream backbone implementations
│   ├── lightea/             # MaoXinn/LightEA
│   ├── dual_amn/            # MaoXinn/Dual-AMN
│   ├── eva/                 # cambridgeltl/eva
│   ├── meaformer/           # zjukg/MEAformer
│   └── pmf_mmea/            # ninibymilk/PMF-MMEA
├── selectors/
│   └── zh_en_25pct/         # Frozen 25% DBP15K ZH-EN selectors for all five backbones
│       ├── lightea/         # error_model.json, spillover_model.json
│       ├── dual_amn/
│       ├── eva/
│       ├── meaformer/
│       └── pmf_mmea/
├── data/                    # All seven 15K benchmark datasets (triples, IDs, attributes)
│   ├── dbp15k_zh_en/
│   ├── dbp15k_ja_en/
│   ├── dbp15k_fr_en/
│   ├── srprs_fr_en/
│   ├── srprs_de_en/
│   ├── openea_en_fr/
│   └── openea_en_de/
├── run_lsr_active.py        # Unified CLI supporting all five backbones in online or frozen mode
├── requirements.txt
└── README.md
```

---

## Requirements

- **Core selector + LightEA**: Python 3.9+, `numpy >= 1.24`, `scipy >= 1.10`.
- **Dual-AMN**: TensorFlow 2 (`tensorflow`, `tf-keras`).
- **EVA / MEAformer / PMF-MMEA**: PyTorch with CUDA (`torch`, `transformers`, `tensorboard`, `easydict`, `tqdm`).

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Structural Backbones (LightEA / Dual-AMN)

**Online LSR-Active** (fits $P$ and $H$ via five-fold cross-fitting from 5% seeds to a 30% budget with zero source annotations):

```bash
python run_lsr_active.py \
  --backbone lightea \
  --dataset data/dbp15k_zh_en \
  --mode online \
  --seed 42 \
  --output runs/lightea_zh_en_online
```

**Frozen transfer** (applies the pre-trained 25% DBP15K ZH-EN selector to any target 15K or 100K dataset with zero target cross-fitting):

```bash
python run_lsr_active.py \
  --backbone dual_amn \
  --dataset data/openea_en_fr \
  --mode frozen \
  --selector-dir selectors/zh_en_25pct/dual_amn \
  --seed 12306 \
  --output runs/dual_amn_openea_en_fr_frozen
```

### 2. Multimodal Backbones (EVA / MEAformer / PMF-MMEA)

Download the precomputed entity visual feature `.pkl` file for the target split (links below) and pass `--image-path`:

```bash
python run_lsr_active.py \
  --backbone meaformer \
  --dataset data/dbp15k_fr_en \
  --image-path /path/to/fr_en_GA_id_img_feature_dict.pkl \
  --mode frozen \
  --selector-dir selectors/zh_en_25pct/meaformer \
  --seed 42 \
  --output runs/meaformer_fr_en_frozen
```

The same CLI supports `--backbone eva` and `--backbone pmf_mmea` in both `--mode online` and `--mode frozen`.

---

## Datasets

All seven 15K knowledge graph benchmarks (structure, alignment pairs, and entity attributes for multimodal benchmarks) are bundled directly under `data/`. Large-scale 100K benchmarks and >100 MB visual feature pickles can be downloaded from their official releases:

| Benchmark | Pairs | Bundled Path | Official Download Source |
| :--- | :---: | :--- | :--- |
| **DBP15K ZH-EN** | 15,000 | `data/dbp15k_zh_en` | [nju-websoft/JAPE](https://github.com/nju-websoft/JAPE) / [zjukg/MEAformer](https://github.com/zjukg/MEAformer) |
| **DBP15K JA-EN** | 15,000 | `data/dbp15k_ja_en` | [nju-websoft/JAPE](https://github.com/nju-websoft/JAPE) / [zjukg/MEAformer](https://github.com/zjukg/MEAformer) |
| **DBP15K FR-EN** | 15,000 | `data/dbp15k_fr_en` | [nju-websoft/JAPE](https://github.com/nju-websoft/JAPE) / [zjukg/MEAformer](https://github.com/zjukg/MEAformer) |
| **SRPRS FR-EN** | 15,000 | `data/srprs_fr_en` | [nju-websoft/RSN](https://github.com/nju-websoft/RSN) / [MaoXinn/LightEA](https://github.com/MaoXinn/LightEA) |
| **SRPRS DE-EN** | 15,000 | `data/srprs_de_en` | [nju-websoft/RSN](https://github.com/nju-websoft/RSN) / [MaoXinn/LightEA](https://github.com/MaoXinn/LightEA) |
| **OpenEA 15K EN-FR** | 15,000 | `data/openea_en_fr` | [nju-websoft/OpenEA](https://github.com/nju-websoft/OpenEA) / [zjukg/MEAformer](https://github.com/zjukg/MEAformer) |
| **OpenEA 15K EN-DE** | 15,000 | `data/openea_en_de` | [nju-websoft/OpenEA](https://github.com/nju-websoft/OpenEA) / [zjukg/MEAformer](https://github.com/zjukg/MEAformer) |
| **DWY100K** (`DBP-WD`, `DBP-YG`) | 100,000 | Download link | [nju-websoft/BootEA](https://github.com/nju-websoft/BootEA) / [MaoXinn/LightEA](https://github.com/MaoXinn/LightEA) |
| **Visual Features** (`.pkl` > 100 MB) | 15,000 | Download link | [zjukg/MEAformer](https://github.com/zjukg/MEAformer) / [cambridgeltl/eva](https://github.com/cambridgeltl/eva) |

---

## Official Backbones and Frozen Selectors

All five alignment backbones follow their official non-iterative architectures and hyperparameters without surface names:

| Backbone | Official Code | Non-Iterative Protocol | Frozen Selector Path | $\ell_2$ | Held-out Acc. ($P$) | Calibrated $\beta$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **LightEA** | `third_party/lightea` ([repo](https://github.com/MaoXinn/LightEA)) | 1 round, depth 2, Sinkhorn top-500 | `selectors/zh_en_25pct/lightea` | 10.0 | 82.16% | 0.9900 |
| **Dual-AMN** | `third_party/dual_amn` ([repo](https://github.com/MaoXinn/Dual-AMN)) | 20 epochs, CSLS $k=10$ | `selectors/zh_en_25pct/dual_amn` | 10.0 | 82.13% | 0.9913 |
| **EVA** | `third_party/eva` ([repo](https://github.com/cambridgeltl/eva)) | 500 epochs, AdamW, CSLS $k=3$ | `selectors/zh_en_25pct/eva` | 10.0 | 84.69% | 0.9830 |
| **MEAformer** | `third_party/meaformer` ([repo](https://github.com/zjukg/MEAformer)) | 250 (DBP) / 500 (OpenEA) epochs, CSLS $k=3$ | `selectors/zh_en_25pct/meaformer` | 1.0 | 84.03% | 0.9585 |
| **PMF-MMEA** | `third_party/pmf_mmea` ([repo](https://github.com/ninibymilk/PMF-MMEA)) | 100 epochs (50 freeze), CSLS $k=3$ | `selectors/zh_en_25pct/pmf_mmea` | 1.0 | 83.57% | 0.9472 |
