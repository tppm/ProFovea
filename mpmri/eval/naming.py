from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POOLS = ["mean", "mean_cls", "cls"]
RESULTS_COLUMNS = [
    "config", "run", "checkpoint", "epoch", "preds_path", "task", "cohort", "sequences", "probe", "pool", "fold",
    "encoder_mode", "raw_skip_mode", "encoder_gflops", "encoder_params_m", "n", "pos",
    "auroc", "auroc_mean", "auroc_std", "penalty", "best_epoch",
    "qwk", "qwk_tuned_train", "qwk_tuned_val","exact_acc", "within1_acc", "spearman", "mae", "pred_std", "alpha_median",
    "auroc_ge2", "sens_ge2", "spec_ge2", "balacc_ge2",
    "auroc_ge3", "sens_ge3", "spec_ge3", "balacc_ge3",
    "auroc_ge4", "sens_ge4", "spec_ge4", "balacc_ge4",
    "r2",
    "dice", "dice_std", "precision", "recall", "f1",
    "n_positive", "precision_any", "recall_any", "f1_any", "recipe",
]


def checkpoint_epoch(checkpoint):
    """Epoch a periodic `epoch={N}.ckpt` snapshot was saved at; None for `last.ckpt` or no checkpoint."""
    if not checkpoint:
        return None
    stem = Path(checkpoint).stem
    if stem.startswith("epoch="):
        return int(stem.removeprefix("epoch="))
    return None


def run_label(checkpoint):
    """Results-table `run` value for a checkpoint.

    checkpoint: encoder path, or None for the untrained random-init floor.
    -> its run directory name, with `_epoch{N}` appended for a periodic snapshot so multiple
        epochs evaluated from the same run don't collide in the results table; "random_init" if
        checkpoint is None.
    """
    if not checkpoint:
        return "random_init"
    run_id = Path(checkpoint).parent.parent.name
    epoch = checkpoint_epoch(checkpoint)
    return f"{run_id}_epoch{epoch}" if epoch is not None else run_id
