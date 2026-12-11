import argparse
import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config_utils import load_config
from mpmri.build import build_model
from mpmri.models.registry import encoder_cost
from mpmri.data import resolve_image_paths
from mpmri.eval.data import EXTERNAL_PATHWAYS, build_eval_loader, glovita_features, seg_config
from mpmri.eval.naming import DEFAULT_POOLS, RESULTS_COLUMNS, checkpoint_epoch, run_label
from mpmri.eval.probe import CV_FOLDS, ISUP_MIN, PIRADS_MIN, SPLITS, TASK_PROBES, extract_features, fold_split


DEFAULT_LABEL_COL = {"cspca": "label", "pirads": "PIRADS_OVERALL", "age": "age", "isup": "gleason_grade_group"}

CONTINUOUS_TASKS = {"age"}

FAMILY_ENCODER_PREFIX = {
    "lejepa": "model.backbone.encoder.",
    "mae": "model.encoder.",
}


def append_to_results_table(row, results_csv):
    """Append one eval row to the shared results CSV, creating it with a header if absent.

    Every eval job appends from its own slurm job, so this opens the file for append and writes
    a single line rather than rewriting the whole table.

    row: flat dict of config name, checkpoint path, and metrics for this eval
    results_csv: path to the shared CSV every bulk-eval run appends to
    """
    unknown = set(row) - set(RESULTS_COLUMNS)
    if unknown:
        raise SystemExit(f"add {sorted(unknown)} to RESULTS_COLUMNS before writing them")

    exists = os.path.exists(results_csv)
    columns = list(pd.read_csv(results_csv, nrows=0).columns) if exists else RESULTS_COLUMNS
    os.makedirs(os.path.dirname(results_csv) or ".", exist_ok=True)
    row_df = pd.DataFrame([row]).reindex(columns=columns)
    row_df.to_csv(results_csv, mode="a", header=not exists, index=False)


def cached_features(features_path, args, case_ids, labels):
    """Features a previous run saved for this checkpoint, studies and labels, or None when absent or stale.

    features_path: npz written after an extraction, or None to skip the cache
    args: parsed CLI args; a different checkpoint path, or a newer checkpoint, makes it stale
    case_ids: (N,) study ids in loader order; a different set or order makes it stale
    labels: (N,) labels in loader order; any changed label makes it stale, other CSV edits do not
    -> ({pool: (N, dims)}, (N,) labels) or None
    """
    if features_path is None or not features_path.exists():
        return None
    saved = np.load(features_path, allow_pickle=True)
    same_checkpoint = str(saved["checkpoint"]) == args.checkpoint
    same_mtime = float(saved["checkpoint_mtime"]) == os.path.getmtime(args.checkpoint)
    same_cases = np.array_equal(saved["case_ids"], case_ids)
    same_labels = np.array_equal(saved["labels"], labels, equal_nan=True)
    if not (same_checkpoint and same_mtime and same_cases and same_labels):
        print(f"stale feature cache, re-extracting: {features_path}")
        return None
    print(f"loaded cached features: {features_path}")
    features = {}
    for name in saved.files:
        if name.startswith("feature_"):
            features[name.removeprefix("feature_")] = saved[name]
    return features, saved["labels"]


def load_encoder_state(cfg, checkpoint, family=None):
    """Build the pathway's encoder and load trained weights into it, left trainable."""
    model = build_model(cfg)

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    prefix = FAMILY_ENCODER_PREFIX[family or cfg["family"]]
    state = {k.removeprefix(prefix): v for k, v in state["state_dict"].items() if k.startswith(prefix)}

    model_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    mismatched = {
        k: (tuple(v.shape), model_shapes[k])
        for k, v in state.items()
        if k in model_shapes and tuple(v.shape) != model_shapes[k]
    }
    if mismatched:
        lines = [
            f"  {k}: checkpoint {ckpt} vs model {built}"
            for k, (ckpt, built) in list(mismatched.items())[:10]
        ]
        raise SystemExit(
            f"{checkpoint} was trained at a different size than this config builds "
            f"({len(mismatched)} of {len(model_shapes)} tensors differ).\n"
            + "\n".join(lines)
            + (f"\n  ... and {len(mismatched) - 10} more" if len(mismatched) > 10 else "")
        )

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"{checkpoint} does not match the {cfg['pathway']} architecture this config builds.\n"
            f"  missing:    {sorted(missing) or 'none'}\n"
            f"  unexpected: {sorted(unexpected) or 'none'}\n"
            "The config must be the one this checkpoint was trained under."
        )

    return model, set(missing)


def load_encoder(cfg, checkpoint, device):
    """Build the pathway's encoder, load trained weights, and freeze it for probing.

    cfg: loaded config; `pathway` selects the encoder architecture
    checkpoint: Lightning training checkpoint, or the external model's own checkpoint
    device: "cuda" or "cpu"
    -> (encoder in eval mode on `device`, names of parameters left at initialization)
    """
    if cfg["pathway"] == "profound":

        from mpmri.models.profound import ProFoundEncoder

        return ProFoundEncoder(cfg, checkpoint, device=device).to(device).eval(), set()

    if cfg["pathway"] == "nnfoundation":
        from mpmri.models.nnfoundation import NNFoundationViT

        return NNFoundationViT(cfg, checkpoint, device=device).to(device).eval(), set()

    model, missing = load_encoder_state(cfg, checkpoint)
    return model.to(device).eval(), missing


def apply_seg_overrides(cfg, args):
    """Point the config's seg block at the benchmark's masks, in place.

    cfg: loaded config
    args: parsed CLI args carrying seg_dir/seg_naming/seg_label/seg_column, None = keep the config's
    """
    seg_overrides = {
        key: value
        for key, value in {
            "dir": args.seg_dir, "naming": args.seg_naming, "label": args.seg_label,
            "column": args.seg_column,
        }.items()
        if value is not None
    }
    if not seg_overrides:
        return
    grid_key = "preset" if cfg["pathway"] in EXTERNAL_PATHWAYS else cfg["pathway"]
    if grid_key == "preset" and "seg" in cfg.get(grid_key, {}):
        cfg[grid_key]["seg"].update(seg_overrides)
        print(f"eval seg override: {cfg[grid_key]['seg']}")
    else:
        print(f"--seg-* given but {cfg['pathway']} config declares no seg block -- ignoring")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--random-init", action="store_true")
    p.add_argument("--labels-csv", required=True)
    p.add_argument("--cohort", default=None)
    p.add_argument("--config-suffix", default="")
    p.add_argument("--task", choices=sorted(TASK_PROBES), default="cspca")
    p.add_argument("--data-root", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--pirads-min", type=int, default=PIRADS_MIN)
    p.add_argument("--isup-min", type=int, default=ISUP_MIN)
    p.add_argument("--group-col", default=None)
    p.add_argument("--seg-dir", default=None)
    p.add_argument("--seg-naming", choices=["study_dir", "picai"], default=None)
    p.add_argument("--seg-label", type=int, default=None)
    p.add_argument("--seg-column", default=None)
    p.add_argument("--pool", nargs="+", choices=["mean", "cls", "mean_cls", "gland"], default=DEFAULT_POOLS)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument(
        "--probes",
        nargs="+",
        choices=sorted({probe for task_probes in TASK_PROBES.values() for probe in task_probes}),
        default=["linear"],
    )
    p.add_argument("--results-csv", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if bool(args.checkpoint) == bool(args.random_init):
        raise SystemExit("pass exactly one of --checkpoint or --random-init")
    cfg = load_config(args.config)
    batch_size = args.batch_size or cfg.get("eval_batch_size", 32)

    pools = list(args.pool)
    apply_seg_overrides(cfg, args)

    gland_seg = cfg["preset"].get("seg") if cfg["pathway"] == "preset" else None
    gland_available = gland_seg is not None and (
        bool(gland_seg.get("column")) or os.path.isdir(gland_seg.get("dir") or "")
    )
    if "gland" in pools and not gland_available:
        print(f"skipping the gland readout: needs the preset pathway and a preset.seg block "
              f"with an existing dir (pathway={cfg['pathway']}, seg={gland_seg})")
        pools = [pool for pool in pools if pool != "gland"]
        if not pools:
            raise SystemExit("--pool gland needs the preset pathway and an existing preset.seg dir")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"config: {args.config}")
    print(f"checkpoint: {args.checkpoint or 'RANDOM INIT (untrained baseline)'}")

    label_col = args.label_col or DEFAULT_LABEL_COL[args.task]
    if cfg["pathway"] == "glovita":
        model, uninitialized = None, set()
    elif args.random_init:
        model, uninitialized = build_model(cfg).to(device).eval(), set()
    else:
        model, uninitialized = load_encoder(cfg, args.checkpoint, device)
    cost = encoder_cost(model, cfg) if cfg["pathway"] == "preset" else {}

    cls_label = "gap" if model is None else getattr(model, "CLS_LABEL", "cls")
    pool_keys = {"cls": cls_label, "mean_cls": f"mean_{cls_label}"}
    pools = [pool_keys.get(pool, pool) for pool in pools]

    data_cfg = cfg["data"]
    data_root = args.data_root or data_cfg["image_root"]
    df = resolve_image_paths(pd.read_csv(args.labels_csv), data_root)
    if "split" not in df.columns:
        raise SystemExit(f"{args.labels_csv} has no split column; run mpmri.eval.tools.make_eval_splits")
    if args.task == "pirads":
        in_task = df[label_col] >= args.pirads_min
        print(f"pirads task on levels {args.pirads_min}..5: keeping {int(in_task.sum())}/{len(df)} studies")
        df = df[in_task].reset_index(drop=True)
    if args.task == "isup":
        in_task = df[label_col] >= args.isup_min
        print(f"isup task on grade groups {args.isup_min}..5: keeping {int(in_task.sum())}/{len(df)} studies")
        df = df[in_task].reset_index(drop=True)
    
    patch_size = None
    plain_cfg = copy.deepcopy(cfg)
    if "gland" in pools:
        cfg = seg_config(
            cfg,
            gland_seg.get("dir"),
            gland_seg.get("naming"),
            gland_seg["label"],
            binarize=gland_seg["binarize"],
            seg_column=gland_seg.get("column"),
        )
        patch_size = cfg["patch"]["t2"]

    if cfg["pathway"] == "glovita":
        dataset_df, features, labels = glovita_features(
            cfg["glovita"]["features_root"], cfg["nnfoundation"]["arch"], args.labels_csv, df, label_col
        )
        case_ids = dataset_df["t2_image_path"].to_numpy(dtype=str)
    else:
        loader = build_eval_loader(cfg, df, label_col, batch_size, args.num_workers)
        if len(loader.dataset) == 0 and "gland" in pools and len(pools) > 1:
            print("no study has a gland mask; dropping the gland readout")
            pools = [pool for pool in pools if pool != "gland"]
            patch_size = None
            loader = build_eval_loader(plain_cfg, df, label_col, batch_size, args.num_workers)
        if len(loader.dataset) == 0:
            reason = (
                f"no study's gland mask (column={gland_seg.get('column')!r}, dir={gland_seg.get('dir')}) "
                f"has a label-{gland_seg['label']} voxel "
                f"(naming={gland_seg.get('naming')!r}, binarize={gland_seg['binarize']}); see the "
                "[ProstateMPPreset] drop count above"
                if "gland" in pools
                else "none of its rows resolved to images on disk"
            )
            raise SystemExit(f"{len(df)} studies in {args.labels_csv}, but {reason}")

    cohort = args.cohort or Path(args.labels_csv).stem + (f"_{args.label_col}" if args.label_col else "")
    base_name = cfg.get("run_name") or Path(args.config).stem
    config_name = base_name + args.config_suffix + ("_random_init" if args.random_init else "")
    eval_dir = None
    features_path = None
    if args.checkpoint:
        eval_root = cfg.get("eval_root")
        eval_dir = Path(eval_root) / config_name if eval_root else Path(args.checkpoint).parent.parent / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        gland_crop = "_gland" if patch_size is not None else ""
        features_path = eval_dir / f"features_{args.task}_{cohort}{gland_crop}.npz"

    if cfg["pathway"] != "glovita":
        dataset_df = loader.dataset.base.df
        case_ids = np.arange(len(dataset_df))
        if "t2_image_path" in dataset_df.columns:
            case_ids = dataset_df["t2_image_path"].to_numpy(dtype=str)
        cached = cached_features(features_path, args, case_ids, loader.dataset.labels)
        if cached is not None:
            features, labels = cached
        else:
            # One encoder pass gives every readout; --pool only selects which of them get probed.
            features, labels = extract_features(model, loader, device, patch_size)
            if features_path is not None:
                saved_features = {f"feature_{pool}": values for pool, values in features.items()}
                np.savez(
                    features_path, labels=labels, case_ids=case_ids, checkpoint=args.checkpoint,
                    checkpoint_mtime=os.path.getmtime(args.checkpoint), **saved_features,
                )
        del loader
    if args.task not in CONTINUOUS_TASKS:
        labels = labels.astype(int)
    # A cls left at initialization is the same vector for every study, so a probe on it would
    # score pure noise and still land a row in the results table. Drop it instead.
    cls_pools = {cls_label, f"mean_{cls_label}"}
    if "cls" in uninitialized and cls_pools & set(pools):
        print("skipping the cls readouts: this checkpoint has no trained cls token")
        pools = [pool for pool in pools if pool not in cls_pools]
        if not pools:
            raise SystemExit("nothing left to probe; rerun with --pool mean")

    split = dataset_df["split"].to_numpy()
    evaluations = [(None, split)]
    if "cv_tenth" in dataset_df.columns:
        cv_tenths = dataset_df["cv_tenth"].to_numpy()
        for fold in range(CV_FOLDS):
            evaluations.append((fold, fold_split(cv_tenths, fold)))
    else:
        print(f"{args.labels_csv} has no cv_tenth column, scoring the fixed split only; "
              "run mpmri.eval.tools.make_eval_splits for the CV folds")

    groups = None
    if args.group_col:
        groups = pd.factorize(dataset_df[args.group_col])[0]
        assert (groups >= 0).all(), f"{args.group_col} has missing values"

    n_groups = len(np.unique(groups)) if groups is not None else len(labels)
    split_sizes = "  ".join(f"{name}={int((split == name).sum())}" for name in SPLITS)
    print(
        f"task={args.task}  n={len(labels)}  patients={n_groups}  {split_sizes}  "
        f"hidden={features['mean'].shape[1]}"
    )
    if args.task in CONTINUOUS_TASKS:
        print(
            f"  labels: mean={labels.mean():.1f}  sd={labels.std():.1f}  "
            f"range=[{labels.min():.0f}, {labels.max():.0f}]"
        )
    else:
        print(
            "  labels: "
            + "  ".join(
                f"{value}:{count}" for value, count in zip(*np.unique(labels, return_counts=True))
            )
        )

    unsupported = set(args.probes) - set(TASK_PROBES[args.task])
    if unsupported:
        raise SystemExit(f"task {args.task} has no {sorted(unsupported)} probe")

    for fold, eval_split in evaluations:
        is_test = eval_split == "test"
        test_labels = labels[is_test]
        positives = int(test_labels.sum()) if args.task == "cspca" else None
        fold_tag = "" if fold is None else f"_fold{fold}"
        results_csv = args.results_csv
        if results_csv and fold is not None:
            results_csv = str(Path(results_csv).with_name(f"{Path(results_csv).stem}_cv.csv"))
        for pool in pools:
            for probe_name in args.probes:
                probe_fn = TASK_PROBES[args.task][probe_name]
                test_levels = None
                if probe_name == "coral":
                    level_min = args.pirads_min if args.task == "pirads" else args.isup_min
                    metrics, test_preds, test_levels = probe_fn(features[pool], labels, eval_split, level_min=level_min)
                elif args.task == "pirads":
                    metrics, test_preds = probe_fn(features[pool], labels, eval_split, pirads_min=args.pirads_min)
                else:
                    metrics, test_preds = probe_fn(features[pool], labels, eval_split)
                summary = "  ".join(f"{name}={value:.3f}" for name, value in metrics.items())
                print(f"[{pool}/{probe_name}{fold_tag}] {summary}")

                if not args.results_csv:
                    continue

                if args.checkpoint:
                    preds_path = eval_dir / f"eval_preds_{args.task}_{cohort}_{pool}_{probe_name}{fold_tag}.npz"
                else:
                    preds_path = (
                        Path(args.results_csv).parent
                        / f"eval_preds_{config_name}_{args.task}_{cohort}_{pool}_{probe_name}{fold_tag}.npz"
                    )
                case_arrays = {"labels": test_labels, "oof_preds": test_preds}
                if test_levels is not None:
                    case_arrays["oof_levels"] = test_levels
                if groups is not None:
                    case_arrays["groups"] = groups[is_test]
                case_arrays["case_ids"] = case_ids[is_test]
                np.savez(preds_path, **case_arrays)

                row = {
                    "config": config_name,
                    "run": run_label(args.checkpoint),
                    "checkpoint": args.checkpoint or "",
                    "epoch": checkpoint_epoch(args.checkpoint),
                    "preds_path": str(preds_path),
                    "task": args.task,
                    "cohort": cohort,
                    "probe": probe_name,
                    "pool": pool,
                    "n": len(test_labels),
                    "pos": positives,
                    "fold": fold,
                    **cost,
                    **metrics,
                }
                append_to_results_table(row, results_csv)
                print(f"appended {args.task}/{pool}/{probe_name} results for {row['config']} "
                      f"to {results_csv}")


if __name__ == "__main__":
    main()
