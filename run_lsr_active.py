#!/usr/bin/env python3
"""Run LSR-Active in online or frozen-transfer mode across any of the five official backbones."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from lsr_active import (
    BACKBONE_NAMES,
    CHANNELS,
    FOLDS,
    PropagationState,
    assign_folds,
    build_graph_state,
    build_intervention_rows,
    create_backbone,
    evaluate_csls,
    evaluate_rankings,
    extract_features,
    load_dataset,
    load_error_model,
    load_spillover_model,
    predict_error_risk,
    sample_initial_seeds,
    save_error_model,
    save_spillover_model,
    select_batch,
    split_unlabelled,
    train_error_model,
    train_spillover_model,
)


def fit_online_selector(
    dataset,
    backbone,
    known_pairs: Sequence[Tuple[int, int]],
    full_sources: np.ndarray,
    full_features: np.ndarray,
    seed: int,
    use_gpu: bool,
) -> Tuple[Dict, Dict]:
    """Train both P(u) and H_r(s) from one five-fold cross-fitting pass over known_pairs."""
    fold_of = assign_folds((s for s, _ in known_pairs), salt=f"lsr_{seed}", num_folds=FOLDS)
    truth = {int(s): int(t) for s, t in known_pairs}

    fold_F: List[np.ndarray] = []
    fold_y: List[np.ndarray] = []
    fold_ids: List[np.ndarray] = []
    fold_states: List[Tuple[PropagationState, List[int]]] = []

    for k in range(FOLDS):
        kept = [(int(s), int(t)) for s, t in known_pairs if fold_of[int(s)] != k]
        hidden = sorted(int(s) for s, _ in known_pairs if fold_of[int(s)] == k)
        left_k, right_k = split_unlabelled(dataset, kept)

        out_k = backbone.fit(kept, left_k, right_k, seed=seed)
        state_k = build_graph_state(dataset, out_k.embeddings, kept, left_k, right_k)
        src_k, F_k, top1_k = extract_features(
            state_k, kept, out_k.pred_sources, out_k.pred_top_targets, out_k.pred_top_scores
        )

        row_of = {int(s): i for i, s in enumerate(src_k.tolist())}
        hidden_idx = np.asarray([row_of[s] for s in hidden], dtype=np.int64)
        wrong_k = np.asarray([int(top1_k[i] != truth[s]) for i, s in zip(hidden_idx, hidden)], dtype=np.float64)

        fold_F.append(F_k[hidden_idx])
        fold_y.append(wrong_k)
        fold_ids.append(np.full(len(hidden), k, dtype=np.int64))
        fold_states.append((PropagationState(state_k, src_k, F_k, use_gpu=use_gpu), hidden))

    # Stage 1: Error risk predictor P(u) via nested cross-validation
    error_model = train_error_model(
        np.vstack(fold_F),
        np.concatenate(fold_y),
        np.concatenate(fold_ids),
    )

    # Stage 2: Reuse the exact same five fold refits as restoration interventions for H_r(s)
    full_risk = predict_error_risk(error_model, full_features)
    fold_parts = [
        build_intervention_rows(prop_k, full_sources, full_risk, hidden_k, error_model, CHANNELS)
        for prop_k, hidden_k in fold_states
    ]
    spillover_model = train_spillover_model(fold_parts, CHANNELS)
    return error_model, spillover_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to two-KG dataset directory.")
    parser.add_argument(
        "--backbone",
        choices=BACKBONE_NAMES,
        default="lightea",
        help="Official alignment backbone to run.",
    )
    parser.add_argument(
        "--image-path",
        type=Path,
        default=None,
        help="Path to entity visual feature .pkl file (required for eva, meaformer, pmf_mmea).",
    )
    parser.add_argument(
        "--mode",
        choices=("online", "frozen"),
        default="online",
        help="online: fit P and H each round via 5-fold cross-fitting; frozen: load saved selector.",
    )
    parser.add_argument(
        "--selector-dir",
        type=Path,
        default=None,
        help="Directory containing error_model.json and spillover_model.json (required for frozen mode).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for logs and results.")
    parser.add_argument("--initial-ratio", type=float, default=0.05, help="Initial labelled seed ratio.")
    parser.add_argument("--batch-ratio", type=float, default=0.05, help="Query batch ratio per round.")
    parser.add_argument("--final-ratio", type=float, default=0.30, help="Target cumulative label ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for initialisation and backbone.")
    parser.add_argument("--epochs", type=int, default=None, help="Override official backbone epoch count.")
    parser.add_argument("--ent-dim", type=int, default=1024, help="LightEA entity embedding dimension.")
    parser.add_argument("--rel-dim", type=int, default=512, help="LightEA relation projection dimension.")
    parser.add_argument("--top-k", type=int, default=500, help="LightEA sparse Sinkhorn candidate shortlist size.")
    parser.add_argument("--no-gpu", action="store_true", help="Disable optional GPU acceleration.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "frozen" and args.selector_dir is None:
        raise SystemExit("--selector-dir is required when --mode frozen is set.")

    use_gpu = not args.no_gpu
    args.output.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset)
    n_total = len(dataset.reference_pairs)
    batch_size = int(round(n_total * args.batch_ratio))
    final_count = int(round(n_total * args.final_ratio))
    known_pairs = sample_initial_seeds(dataset.reference_pairs, args.initial_ratio, seed=args.seed)

    backbone = create_backbone(
        args.backbone,
        dataset,
        image_path=args.image_path,
        epochs=args.epochs,
        ent_dim=args.ent_dim,
        rel_dim=args.rel_dim,
        top_k=args.top_k,
        use_gpu=use_gpu,
    )

    frozen_error, frozen_spillover = None, None
    if args.mode == "frozen":
        frozen_error = load_error_model(args.selector_dir / "error_model.json")
        frozen_spillover = load_spillover_model(args.selector_dir / "spillover_model.json")

    history = []
    round_idx = 0
    while True:
        left, right = split_unlabelled(dataset, known_pairs)
        fit_start = time.perf_counter()
        out = backbone.fit(known_pairs, left, right, seed=args.seed)
        fit_secs = time.perf_counter() - fit_start

        if hasattr(backbone, "csls_k"):
            metrics = evaluate_csls(out.embeddings, left, right, dataset.oracle, csls_k=backbone.csls_k)
        else:
            metrics = evaluate_rankings(out.pred_sources, out.pred_top_targets, dataset.oracle)

        entry = {
            "round": round_idx,
            "labelled_pairs": len(known_pairs),
            "budget_pct": round(100.0 * len(known_pairs) / n_total, 2),
            "unlabelled_pairs": len(left),
            "hits1": round(metrics["hits1"], 4),
            "hits10": round(metrics["hits10"], 4),
            "mrr": round(metrics["mrr"], 4),
            "backbone_seconds": round(fit_secs, 3),
        }
        print(
            f"[Round {round_idx}] backbone={args.backbone} labels={len(known_pairs)}/{n_total} "
            f"({entry['budget_pct']:.1f}%) Hits@1={entry['hits1']:.2f} Hits@10={entry['hits10']:.2f} "
            f"MRR={entry['mrr']:.2f} fit={fit_secs:.1f}s",
            flush=True,
        )

        if len(known_pairs) >= final_count:
            history.append(entry)
            break

        sel_start = time.perf_counter()
        state = build_graph_state(dataset, out.embeddings, known_pairs, left, right)
        sources, F, _ = extract_features(
            state, known_pairs, out.pred_sources, out.pred_top_targets, out.pred_top_scores
        )
        prop_state = PropagationState(state, sources, F, use_gpu=use_gpu)

        if args.mode == "online":
            error_model, spillover_model = fit_online_selector(
                dataset, backbone, known_pairs, sources, F, seed=args.seed, use_gpu=use_gpu
            )
            snap_dir = args.output / "selectors" / f"labels_{len(known_pairs)}"
            save_error_model(snap_dir / "error_model.json", error_model)
            save_spillover_model(snap_dir / "spillover_model.json", spillover_model)
        else:
            error_model, spillover_model = frozen_error, frozen_spillover

        risk = predict_error_risk(error_model, F)
        take = min(batch_size, final_count - len(known_pairs), len(sources))
        chosen_idx, summary = select_batch(prop_state, risk, spillover_model, take)
        sel_secs = time.perf_counter() - sel_start

        entry["selection_seconds"] = round(sel_secs, 3)
        entry["beta"] = round(summary["beta"], 4)
        entry["predicted_direct_gain"] = round(summary["predicted_direct_gain"], 2)
        entry["predicted_spillover_gain"] = round(summary["predicted_spillover_gain"], 2)
        history.append(entry)

        queried_sources = sources[chosen_idx].tolist()
        known_pairs = sorted(known_pairs + [(int(s), dataset.oracle[int(s)]) for s in queried_sources])
        round_idx += 1

    payload = {
        "dataset": dataset.name,
        "backbone": args.backbone,
        "mode": args.mode,
        "seed": args.seed,
        "initial_ratio": args.initial_ratio,
        "batch_ratio": args.batch_ratio,
        "final_ratio": args.final_ratio,
        "history": history,
    }
    (args.output / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
