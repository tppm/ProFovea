import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from config_utils import load_config
from mpmri.build import build_model
from mpmri.data import ProstateMPPreset, resolve_image_paths
from mpmri.eval.data import EXTERNAL_PATHWAYS, build_eval_loader, build_labeled_train_loader
from mpmri.eval.probe import (
    ISUP_BINARY_CUTOFFS,
    ISUP_MAX,
    ISUP_MIN,
    PIRADS_MAX,
    PIRADS_MIN,
    SPLITS,
    CoralHead,
    _ordinal_metrics,
    _regression_metrics,
    _to_device,
    coral_expected_score,
    coral_levels,
    coral_loss,
    fold_split,
)
from mpmri.eval.naming import checkpoint_epoch, run_label
from mpmri.eval.run_eval import (
    DEFAULT_LABEL_COL, append_to_results_table, apply_seg_overrides, load_encoder, load_encoder_state,
)
from mpmri.training.param_groups import decay_lr_param_groups, decay_undecay_split
from mpmri.training.schedules import warmup_cosine_scheduler

UNDECAYED_TOKENS = {"cls", "mask_token", "position_embeddings"}
TASKS = ("cspca", "pirads", "isup", "age")
BALANCED_TASKS = ("cspca", "pirads", "isup")
PROBE_NAME = "supervised"


class SupervisedModel(torch.nn.Module):
    """Encoder plus a task head on one pooled readout, trained end to end.

    cfg: pathway config whose encoder is built
    task: one of `TASKS`; pirads/isup get a `CoralHead`, cspca/age a single logit
    pool: "mean", "cls" or "mean_cls", the same readouts `extract_features` gives the probes
    pirads_min: lowest PI-RADS level of the task
    isup_min: lowest ISUP grade group of the task
    checkpoint: pretrained encoder to start from, None for random init; ProFound's own released weights for "profound"
    """

    def __init__(self, cfg, task, pool, pirads_min, isup_min, checkpoint=None):
        super().__init__()
        if cfg["pathway"] in EXTERNAL_PATHWAYS:
            self.encoder, _ = load_encoder(cfg, checkpoint, "cpu")
        else:
            if checkpoint:
                self.encoder, _ = load_encoder_state(cfg, checkpoint)
            else:
                self.encoder = build_model(cfg)
            self.encoder.mask_token.requires_grad_(False)
        self.pool = pool
        hidden = cfg["train"]["hidden"]
        in_dim = 2 * hidden if pool == "mean_cls" else hidden
        if task == "pirads":
            self.head = CoralHead(in_dim, PIRADS_MAX - pirads_min)
        elif task == "isup":
            self.head = CoralHead(in_dim, ISUP_MAX - isup_min)
        else:
            self.head = torch.nn.Linear(in_dim, 1)

    def forward(self, batch):
        cls_token, patch_tokens = self.encoder(batch)
        mean_tokens = patch_tokens.mean(dim=1)
        readouts = {
            "mean": mean_tokens,
            "cls": cls_token,
            "mean_cls": torch.cat([mean_tokens, cls_token], dim=1),
        }
        return self.head(readouts[self.pool])


def task_loss(task, logits, labels, pirads_min, isup_min, target_mean, target_std):
    """Training loss for one batch.

    logits: `SupervisedModel` output, float32
    labels: (B,) raw task labels
    target_mean, target_std: train-split moments standardising the age target
    """
    if task == "pirads":
        return coral_loss(logits, coral_levels(labels, pirads_min, PIRADS_MAX))
    if task == "isup":
        return coral_loss(logits, coral_levels(labels, isup_min, ISUP_MAX))
    if task == "cspca":
        return F.binary_cross_entropy_with_logits(logits.squeeze(1), labels)
    standardized = (labels - target_mean) / target_std
    return F.mse_loss(logits.squeeze(1), standardized)


def decode(task, logits, pirads_min, isup_min, target_mean, target_std):
    """Head logits -> predictions on the probes' scale: expected level, P(csPCa), or age in years."""
    if task == "pirads":
        return coral_expected_score(logits, pirads_min)
    if task == "isup":
        return coral_expected_score(logits, isup_min)
    if task == "cspca":
        return torch.sigmoid(logits.squeeze(1))
    return logits.squeeze(1) * target_std + target_mean


def task_metrics(task, labels, preds, levels, pirads_min, isup_min):
    """The same metrics the task's probe reports, from test predictions.

    levels: (N,) CORAL-decoded levels of pirads/isup, as `coral_probe` decodes them
    """
    if task == "cspca":
        return {"auroc": float(roc_auc_score(labels, preds))}
    if task == "pirads":
        return _ordinal_metrics(labels, preds, pirads_min, pred_levels=levels)
    if task == "isup":
        return _ordinal_metrics(labels, preds, isup_min, ISUP_MAX, ISUP_BINARY_CUTOFFS, levels)
    return _regression_metrics(labels, preds)


@torch.no_grad()
def predict(model, loader, device, args, target_mean, target_std):
    """Decoded predictions for every study in `loader`, in loader order.

    -> ((N,) predictions on the probes' scale, (N,) CORAL levels for pirads/isup, zeros for cspca/age)
    """
    model.eval()
    level_min = args.pirads_min if args.task == "pirads" else args.isup_min
    preds, levels = [], []
    for batch in loader:
        batch.pop("label")
        batch.pop("seg", None)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(_to_device(batch, device)).float()
        decoded = decode(args.task, logits, args.pirads_min, args.isup_min, target_mean, target_std)
        preds.append(decoded.cpu())
        if args.task in ("pirads", "isup"):
            levels.append((level_min + (logits > 0).sum(dim=1)).cpu())
        else:
            levels.append(torch.zeros(len(logits), dtype=torch.long))
    return torch.cat(preds).numpy(), torch.cat(levels).numpy()


@torch.no_grad()
def mean_loss(model, loader, device, args, target_mean, target_std):
    """Mean `task_loss` of `model` over every study in `loader`, in eval mode."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        labels = batch.pop("label").to(device)
        batch.pop("seg", None)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(_to_device(batch, device))
        loss = task_loss(args.task, logits.float(), labels, args.pirads_min, args.isup_min, target_mean, target_std)
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


def train_and_predict(cfg, args, label_col, train_df, val_df, test_df, device, writer):
    """Train a `SupervisedModel` on the train split, keep its best val-loss epoch, predict the test split.

    cfg: pathway config; `cfg["supervised"]` holds the training schedule, `layer_decay` < 1 decays the lr towards the stem
    args: parsed CLI args (task, pool, pirads_min, isup_min, num_workers, seed, checkpoint)
    train_df, val_df, test_df: the cohort's splits, image paths resolved
    writer: TensorBoard `SummaryWriter` for per-step train loss, lr and batch size and per-epoch val loss, or None
    -> ((len(test_df),) predictions, (len(test_df),) CORAL levels, best epoch), `test_df` order
    """
    torch.manual_seed(args.seed)
    train_cfg = cfg["supervised"]
    train_loader = build_labeled_train_loader(
        cfg, train_df, label_col, train_cfg["batch_size"], args.num_workers,
        aug_spec=cfg["aug"]["base"], balance_classes=args.task in BALANCED_TASKS,
    )
    val_loader = build_eval_loader(cfg, val_df, label_col, train_cfg["batch_size"], args.num_workers)
    test_loader = build_eval_loader(cfg, test_df, label_col, train_cfg["batch_size"], args.num_workers)
    train_labels = train_df[label_col].to_numpy(dtype="float32")
    target_mean = float(train_labels.mean())
    target_std = float(train_labels.std())

    model = SupervisedModel(cfg, args.task, args.pool, args.pirads_min, args.isup_min, args.checkpoint).to(device)
    layer_decay = train_cfg.get("layer_decay", 1.0)
    if layer_decay < 1.0:
        encoder_prefix = "encoder.encoder." if cfg["pathway"] == "profound" else "encoder."
        param_groups = decay_lr_param_groups(
            model.named_parameters(), encoder_prefix, train_cfg["lr"], train_cfg["weight_decay"], layer_decay,
            cfg["train"]["layers"], 1.0,
        )
        optimizer = torch.optim.AdamW(param_groups)
    else:
        decayed, undecayed = decay_undecay_split(model.named_parameters(), UNDECAYED_TOKENS)
        optimizer = torch.optim.AdamW(
            [
                {"params": decayed, "weight_decay": train_cfg["weight_decay"]},
                {"params": undecayed, "weight_decay": 0.0},
            ],
            lr=train_cfg["lr"],
        )
    total_steps = train_cfg["epochs"] * len(train_loader)
    warmup_steps = train_cfg["warmup_epochs"] * len(train_loader)
    scheduler = warmup_cosine_scheduler(
        optimizer, total_steps, warmup_steps, eta_min=train_cfg["lr"] / 1000
    )["scheduler"]

    best_val_loss, best_epoch, best_state = float("inf"), None, None
    for epoch in range(train_cfg["epochs"]):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            labels = batch.pop("label").to(device)
            batch.pop("seg", None)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(_to_device(batch, device))
            loss = task_loss(args.task, logits.float(), labels, args.pirads_min, args.isup_min, target_mean, target_std)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if writer is not None:
                step = len(losses) - 1 + epoch * len(train_loader)
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("train/batch_size", len(labels), step)
        val_loss = mean_loss(model, val_loader, device, args, target_mean, target_std)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if writer is not None:
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/best_epoch", best_epoch, epoch)
        print(
            f"epoch {epoch}  loss={np.mean(losses):.4f}  val_loss={val_loss:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    print(f"best epoch {best_epoch}  val_loss={best_val_loss:.4f}")
    model.load_state_dict(best_state)
    test_preds, test_levels = predict(model, test_loader, device, args, target_mean, target_std)
    return test_preds, test_levels, best_epoch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--labels-csv", required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--cohort", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--pirads-min", type=int, default=PIRADS_MIN)
    p.add_argument("--isup-min", type=int, default=ISUP_MIN)
    p.add_argument("--group-col", default=None)
    p.add_argument("--seg-dir", default=None)
    p.add_argument("--seg-naming", choices=["study_dir", "picai"], default=None)
    p.add_argument("--seg-label", type=int, default=None)
    p.add_argument("--seg-column", default=None)
    p.add_argument("--pool", choices=["mean", "cls", "mean_cls"], default="mean_cls")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--results-csv", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--recipe", default=None)
    p.add_argument("--fold", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    apply_seg_overrides(cfg, args)
    probe_name = PROBE_NAME
    if args.recipe:
        cfg["supervised"] = yaml.safe_load(Path(args.recipe).read_text())
        if cfg["pathway"] == "nnfoundation":
            cfg["nnfoundation"]["gradient_checkpointing"] = True
        elif cfg["pathway"] != "profound":
            cfg["model"]["gradient_checkpointing"] = True
        probe_name = Path(args.recipe).stem
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    label_col = args.label_col or DEFAULT_LABEL_COL[args.task]
    df = resolve_image_paths(pd.read_csv(args.labels_csv), args.data_root or cfg["data"]["image_root"])
    if "split" not in df.columns:
        raise SystemExit(f"{args.labels_csv} has no split column; run mpmri.eval.tools.make_eval_splits")
    if args.task == "pirads":
        df = df[df[label_col] >= args.pirads_min]
    if args.task == "isup":
        df = df[df[label_col] >= args.isup_min]
    df = df[df[label_col].notna()].reset_index(drop=True)
    uncached_cfg = {**cfg, "preset": {**cfg["preset"], "cache_dir": None}}
    dataset_df = ProstateMPPreset(uncached_cfg, df).df.reset_index(drop=True)

    labels = dataset_df[label_col].to_numpy(dtype="float32")
    if args.task != "age":
        labels = labels.astype(int)
    groups = pd.factorize(dataset_df[args.group_col])[0] if args.group_col else None
    split = dataset_df["split"].to_numpy()
    if args.fold is not None:
        split = fold_split(dataset_df["cv_tenth"].to_numpy(), args.fold)
    is_test = split == "test"
    train_df, val_df, test_df = (dataset_df[split == name].reset_index(drop=True) for name in SPLITS)
    print(
        f"task={args.task}  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}  "
        f"pool={args.pool}  fold={args.fold}  config={args.config}"
    )

    cohort = args.cohort or Path(args.labels_csv).stem + (f"_{args.label_col}" if args.label_col else "")
    config_name = cfg.get("run_name") or Path(args.config).stem
    fold_tag = "" if args.fold is None else f"_fold{args.fold}"
    results_csv = args.results_csv
    if results_csv and args.fold is not None:
        results_csv = str(Path(results_csv).with_name(f"{Path(results_csv).stem}_cv.csv"))
    writer = None
    if args.results_csv:
        tensorboard_root = Path(args.results_csv).parent / "tensorboard"
        run_name = f"{config_name}_{args.task}_{cohort}_{args.pool}_{probe_name}{fold_tag}"
        writer = TensorBoardLogger(save_dir=str(tensorboard_root), name=run_name).experiment
        print(f"tensorboard: {tensorboard_root / run_name}")

    test_preds, test_levels, best_epoch = train_and_predict(
        cfg, args, label_col, train_df, val_df, test_df, device, writer
    )
    test_labels = labels[is_test]
    metrics = task_metrics(args.task, test_labels, test_preds, test_levels, args.pirads_min, args.isup_min)
    print("  ".join(f"{name}={value:.3f}" for name, value in metrics.items()))

    if not args.results_csv:
        return

    preds_path = (
        Path(args.results_csv).parent
        / f"eval_preds_{config_name}_{args.task}_{cohort}_{args.pool}_{probe_name}{fold_tag}.npz"
    )
    case_arrays = {"labels": test_labels, "oof_preds": test_preds}
    if args.task in ("pirads", "isup"):
        case_arrays["oof_levels"] = test_levels
    if groups is not None:
        case_arrays["groups"] = groups[is_test]
    case_arrays["case_ids"] = test_df["t2_image_path"].to_numpy(dtype=str)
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
        "pool": args.pool,
        "fold": args.fold,
        "encoder_mode": "finetune",
        "best_epoch": best_epoch,
        "n": len(test_labels),
        "pos": int(test_labels.sum()) if args.task == "cspca" else None,
        **metrics,
    }
    append_to_results_table(row, results_csv)
    print(f"appended {args.task}/{cohort}/{probe_name}{fold_tag} results for {config_name} to {results_csv}")


if __name__ == "__main__":
    main()
