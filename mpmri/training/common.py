import os
import re
from datetime import datetime
from pathlib import Path
import monai.data.meta_tensor
import monai.utils.enums
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.serialization
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from mpmri.models.registry import encoder_cost
from mpmri.training.lightning_common import GpuStatsCallback, periodic_checkpoint

LR_REFERENCE_BATCH = 256
LR_SCALING_EXPONENTS = {"none": 0.0, "sqrt": 0.5, "linear": 1.0}

torch.serialization.add_safe_globals(
    [
        monai.data.meta_tensor.MetaTensor,
        monai.utils.enums.TraceKeys,
        monai.utils.enums.MetaKeys,
        monai.utils.enums.SpaceKeys,
    ]
)


def resolve_run_dir(cfg, run_id, resume):
    """The directory a run's checkpoints/tensorboard/config live under.

    cfg: composed config; `family`, `run_name`, `log_root` are literal top-level scalars.
    run_id: this run's id, ignored when `resume` is set.
    resume: an existing run directory to resume into, or None for a fresh run.
    -> run directory path
    """
    if resume:
        return Path(resume)
    return Path(cfg["log_root"]) / cfg["family"] / cfg["run_name"] / str(run_id)


def _previous_world_size(run_dir):
    """World size an earlier launch of `run_dir` trained with, or None if nothing records it.

    run_dir: existing run directory being resumed
    -> `world_size.txt` if present, else the last Lightning "MEMBER: r/N" line in the run's job logs
    """
    world_size_path = run_dir / "world_size.txt"
    if world_size_path.exists():
        return int(world_size_path.read_text())
    world_size = None
    job_logs = sorted((run_dir / "logs").glob("*_log.*"), key=lambda path: path.stat().st_mtime)
    for job_log in job_logs:
        for match in re.finditer(r"MEMBER: \d+/(\d+)", job_log.read_text(errors="ignore")):
            world_size = int(match.group(1))
    return world_size


def accumulation_steps(t, world_size):
    """Micro-batches per optimizer step, so `train.global_batch_size` holds whatever the per-GPU batch.

    t: train config; without `global_batch_size`, `accum_steps` (default 1) is used as is
    world_size: number of DDP processes
    -> accumulation steps
    """
    if "global_batch_size" not in t:
        return t.get("accum_steps", 1)
    per_step_batch = t["batch_size"] * world_size
    if t["global_batch_size"] % per_step_batch:
        raise SystemExit(
            f"global_batch_size={t['global_batch_size']} is not a multiple of "
            f"batch_size x world_size = {per_step_batch}"
        )
    return t["global_batch_size"] // per_step_batch


def scaled_peak_lr(module, warmup_steps):
    """`train.lr` scaled from `LR_REFERENCE_BATCH` to the global batch; logs the resolved optim settings.

    module: LightningModule with `cfg` and an attached trainer
    warmup_steps: warmup length in optimizer steps, logged alongside
    -> peak lr
    """
    t = module.cfg["train"]
    trainer = module.trainer
    lr_scaling = t.get("lr_scaling", "sqrt")
    global_batch = t["batch_size"] * trainer.world_size * trainer.accumulate_grad_batches
    batch_ratio = global_batch / LR_REFERENCE_BATCH
    lr = t["lr"] * batch_ratio ** LR_SCALING_EXPONENTS[lr_scaling]

    optim_summary = {
        "optim/base_lr": t["lr"],
        "optim/peak_lr": lr,
        "optim/lr_scaling": lr_scaling,
        "optim/global_batch": global_batch,
        "optim/warmup_steps": warmup_steps,
        "optim/total_steps": trainer.estimated_stepping_batches,
    }
    module.logger.log_hyperparams(optim_summary)
    if trainer.is_global_zero:
        print(optim_summary)
    return lr


def clip_and_log_grad_norm(module, max_norm):
    """Clip every gradient-carrying parameter's gradients to total norm `max_norm` and log the pre-clip norm.

    module: LightningModule whose gradients were just unscaled
    max_norm: clipping threshold, or None/0 to only log
    """
    parameters = [parameter for parameter in module.parameters() if parameter.grad is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm or float("inf"))
    module.log("grad/norm_preclip", grad_norm, on_step=True, on_epoch=False)


def log_encoder_cost(module, encoder):
    """Log `encoder_cost` as `cost/*` hparams and print it; preset pathway only, where every view has one fixed size.

    module: LightningModule with `cfg` and an attached trainer/logger
    encoder: the backbone downstream tasks use
    """
    if module.cfg["pathway"] != "preset":
        return
    cost = {f"cost/{name}": value for name, value in encoder_cost(encoder, module.cfg).items()}
    module.logger.log_hyperparams(cost)
    if module.trainer.is_global_zero:
        print(cost)


def run_training(
    cfg, module, loader, strategy="ddp", accumulate_grad_batches=None, gradient_clip_val=None,
    val_loader=None, best_metric=None,
):
    t = cfg["train"]
    distributed = "RANK" in os.environ
    if t.get("compile", True):
        backbone = module.model if hasattr(module, "model") else module.encoder
        backbone.compile()

    run_id = cfg.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = resolve_run_dir(cfg, run_id, cfg.resume)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [GpuStatsCallback(), periodic_checkpoint(checkpoint_dir, t["checkpoint_every"])]
    if best_metric:
        best_checkpoint = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="best",
            monitor=best_metric,
            mode="max",
            save_top_k=1,
            enable_version_counter=False,
        )
        callbacks.append(best_checkpoint)

    trainer = pl.Trainer(
        max_epochs=t["epochs"],
        accelerator="gpu",
        devices=int(os.environ["LOCAL_WORLD_SIZE"]) if distributed else 1,
        strategy=strategy if distributed else "auto",
        precision="bf16-mixed",
        accumulate_grad_batches=accumulate_grad_batches or 1,
        gradient_clip_val=gradient_clip_val,
        check_val_every_n_epoch=t.get("check_val_every_n_epoch", 1),
        log_every_n_steps=t.get("log_every_n_steps", 50),
        logger=TensorBoardLogger(save_dir=str(run_dir), name="tensorboard", version=""),
        callbacks=callbacks,
        default_root_dir=str(run_dir),
    )

    last_ckpt = checkpoint_dir / "last.ckpt"
    resume_ckpt = last_ckpt if cfg.resume and last_ckpt.exists() else None
    previous_world_size = _previous_world_size(run_dir) if resume_ckpt else None
    if previous_world_size is not None and previous_world_size != trainer.world_size:
        raise SystemExit(
            f"{run_dir} was trained with world_size={previous_world_size}, this launch has "
            f"world_size={trainer.world_size}: the global batch and LR schedule would change mid-run"
        )

    if trainer.is_global_zero:
        from config_utils import dump_config

        (run_dir / "config.yaml").write_text(dump_config(cfg))
        (run_dir / "world_size.txt").write_text(str(trainer.world_size))
        global_batch = t["batch_size"] * trainer.world_size * (accumulate_grad_batches or 1)
        print(f"{run_dir}\n  {len(loader)} steps/epoch")
        print(f"  world_size={trainer.world_size}, global batch={global_batch}")
    if cfg.resume and resume_ckpt is None:
        print(f"no {last_ckpt} yet, starting {run_dir} from scratch")
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=val_loader, ckpt_path=resume_ckpt)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    return run_dir
