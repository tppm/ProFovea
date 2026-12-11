import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


def periodic_checkpoint(checkpoint_dir, checkpoint_every):
    """preconfiged wrapper for `ModelCheckpoint"""
    return ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="epoch={epoch}",
        auto_insert_metric_name=False,
        every_n_epochs=checkpoint_every,
        save_top_k=-1,
        save_last=True,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )


class GpuStatsCallback(pl.Callback):
    """Logs the same two numbers `nvidia-smi` shows: GPU utilization % and memory-used %, plus GB used and GPU name."""

    def on_train_start(self, trainer, pl_module):
        if not torch.cuda.is_available() or not trainer.is_global_zero:
            return
        trainer.logger.experiment.add_text("gpu/device_name", torch.cuda.get_device_name(0))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not torch.cuda.is_available():
            return
        free, total = torch.cuda.mem_get_info()
        used = total - free
        pl_module.log("gpu/mem_pct", 100 * used / total, on_step=True, on_epoch=False)
        pl_module.log("gpu/mem_used_gb", used / 1024**3, on_step=True, on_epoch=False)
        try:
            pl_module.log("gpu/util_pct", float(torch.cuda.utilization()), on_step=True, on_epoch=False)
        except (ModuleNotFoundError, RuntimeError):
            pass
