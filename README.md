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

---

## 28-Dimensional Scale-Free Entity Features (`lsr_active/features.py`)

Every unlabelled source entity $u \in U$ is represented by 28 features organised into four complementary aspects (standardised with training means and standard deviations before fitting the $\ell_2$-regularised logistic error predictor $P$):

| Aspect | # | Feature Name | Definition / Source |
| :--- | :-: | :--- | :--- |
| **1. Candidate Competition** (13) | 1 | `margin` | Top-1 minus top-2 raw cosine similarity ($s_1^{\cos} - s_2^{\cos}$) |
| | 2 | `top1_cos` | Top-1 raw cosine similarity ($s_1^{\cos}$) |
| | 3 | `entropy` | Normalised Shannon entropy of top-5 softmax weights $K_{u:}$ ($\tau = 0.1$) |
| | 4 | `mutual` | Indicator that $u$ achieves the highest raw cosine score among all sources targeting $u$'s raw top-1 target $t_1$ |
| | 5 | `rev_gap` | $u$'s raw cosine score to $t_1$ minus the best competing source score to $t_1$ |
| | 6 | `log_pop` | $\log(1 + \text{top-1 incoming count of } t_1)$ |
| | 7 | `rev_share` | Reverse softmax probability share of $u$ among sources competing for $t_1$ |
| | 8 | `anchor_frac` | Fraction of $u$'s structural neighbours already in the labelled seed set |
| | 9 | `log_degree` | Normalised $\log(1 + \deg(u))$ on the undirected source graph |
| | 10 | `src_cover` | Maximum cosine similarity from $u$ to any currently labelled source entity |
| | 11 | `tgt_cover` | Maximum cosine similarity from $t_1$ to any currently labelled target entity |
| | 12 | `tgt_anchor` | Fraction of $t_1$'s structural neighbours already in the labelled seed set |
| | 13 | `nbr_low_margin` | Fraction of $u$'s structural neighbours with below-median margin |
| **2. Prediction Confidence** (7) | 14 | `sink_top1` | Decoded top-1 match score $\hat{s}_1(u)$ (Sinkhorn / CSLS) |
| | 15 | `sink_margin` | Decoded top-1 minus top-2 match score ($\hat{s}_1(u) - \hat{s}_2(u)$) |
| | 16 | `sink_agree` | Indicator that decoded top-1 target matches raw cosine top-1 target $t_1$ |
| | 17 | `sink_conf` | High-confidence indicator $\mathbb{I}[\hat{s}_1(u) > 0.5]$ |
| | 18 | `nbr_conf` | Fraction of $u$'s neighbours with $\hat{s}_1 > 0.5$ |
| | 19 | `nbr_open` | Fraction of $u$'s unlabelled neighbours with $\hat{s}_1 \le 0.5$ |
| | 20 | `log_open_nbrs` | $\log(1 + \text{count of unlabelled neighbours with } \hat{s}_1 \le 0.5)$ |
| **3. Neighbourhood Support** (3) | 21 | `nbr_support` | Fraction of $u$'s weighted neighbour-alignment support corroborating decoded top-1 target |
| | 22 | `nbr_support_margin` | Weighted neighbour-alignment support gap between decoded top-1 and top-2 targets |
| | 23 | `nbr_evidence` | $\log(1 + \text{total weighted neighbour-alignment support around } u)$ |
| **4. Scale-Free Ranking** (5) | 24 | `margin_pct` | Within-pool percentile rank of `margin` |
| | 25 | `sink_top1_pct` | Within-pool percentile rank of `sink_top1` |
| | 26 | `nbr_support_pct` | Within-pool percentile rank of `nbr_support` |
| | 27 | `log_degree_pct` | Within-pool percentile rank of `log_degree` |
| | 28 | `top1_rank` | Within-pool descending percentile rank of `sink_top1` |

*Note: `top1_rank` and `sink_top1_pct` are complementary descending/ascending percentile views of `sink_top1` (linearly collinear up to ties); because $P(u)$ is fitted with $\ell_2$-regularised logistic regression on standardised features, this representation is numerically stable.*

---

## Experimental Protocol Details

- **Selector hyperparameters (fixed across all 33 main settings)**: top-$k = 5$ cosine candidates, softmax temperature $\tau = 0.1$, five deterministic hash folds for cross-fitting, $\ell_2$ penalty grid $\{0.1, 1, 10, 100\}$ selected by nested leave-one-fold-out log loss, 12-parameter OLS spillover fit across $(M_1, M_2, M_3)$, and leave-one-fold-out calibration of $\beta \in [0, 1]$. All external baselines use their official implementations and default configurations.
- **12-setting ablation suite (Figure 3)**: six structural settings (`LightEA` and `Dual-AMN` on `DBP15K ZH-EN`, `SRPRS FR-EN`, and `OpenEA EN-FR`) and six multimodal settings (`EVA`, `MEAformer`, and `PMF-MMEA` on `DBP15K ZH-EN` and `OpenEA EN-FR`), evaluated on paired `seed 42` runs.
- **6-setting annotation noise suite (Figure 5c)**: `LightEA`, `Dual-AMN`, and `EVA` on `DBP15K ZH-EN` and `OpenEA EN-FR` under 5%, 10%, and 20% automated-labelling noise (`seed 42`).
