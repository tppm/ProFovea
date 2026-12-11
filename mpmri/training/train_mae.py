import os
import hydra
import pytorch_lightning as pl
import torch
from mpmri.build import build_loader
from mpmri.data import describe_split, load_split
from mpmri.pretraining.mae import MAE, build_mae_transform, mae_loss, normalize_patches, patchify, sequence_patchify
from mpmri.training.common import accumulation_steps, clip_and_log_grad_norm, log_encoder_cost, run_training, scaled_peak_lr
from mpmri.training.param_groups import decay_undecay_split
from mpmri.training.schedules import warmup_cosine_scheduler

UNDECAYED_TOKENS = {"cls", "register_tokens", "mask_token", "position_embeddings"}


def param_groups(module, weight_decay):
    """Split parameters into a decayed group (weight matrices) and an undecayed one.

    module: the model whose parameters are being split.
    weight_decay: decay applied to the weight matrices; the other group gets 0.
    -> two AdamW param group dicts.
    """
    decayed, undecayed = decay_undecay_split(module.named_parameters(), UNDECAYED_TOKENS)
    return [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": undecayed, "weight_decay": 0.0},
    ]


class MAEModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        if cfg["pathway"] != "preset":
            raise ValueError("MAE needs pathway: preset -- its masking needs one dense token grid")
        self.cfg = cfg
        self.model = MAE(cfg)
        self.transform = build_mae_transform(cfg)
        self.patch_size = tuple(cfg["patch"]["t2"])

    def training_step(self, batch, batch_idx):
        view = self.transform(batch)
        image = view["image"]
        predicted, mask = self.model(image)
        patches = sequence_patchify(image, self.patch_size) if self.model.per_sequence else patchify(image, self.patch_size)
        target = patches
        if self.cfg["train"].get("norm_pix_loss", True):
            target = normalize_patches(patches)
        predicted, target = predicted.float(), target.float()
        loss = mae_loss(predicted, target, mask)

        batch_size = self.cfg["train"]["batch_size"]
        self.log("loss/step", loss, on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("loss/epoch", loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("lr/step", self.lr_schedulers().get_last_lr()[0], on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("epoch/step", float(self.current_epoch), on_step=True, on_epoch=False, batch_size=batch_size)
        return loss

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        clip_and_log_grad_norm(self, self.cfg["train"].get("clip_grad"))

    def configure_optimizers(self):
        t = self.cfg["train"]
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = t["warmup_steps"]
        lr = scaled_peak_lr(self, warmup_steps)
        log_encoder_cost(self, self.model.encoder)

        betas = tuple(t.get("betas", (0.9, 0.999)))
        opt = torch.optim.AdamW(param_groups(self.model, t["weight_decay"]), lr=lr, betas=betas)
        return {
            "optimizer": opt,
            "lr_scheduler": warmup_cosine_scheduler(opt, total_steps, warmup_steps, eta_min=lr / 1000),
        }


@hydra.main(config_path="../conf", config_name="train_mae", version_base=None)
def main(cfg):
    torch.set_float32_matmul_precision("high")
    t = cfg["train"]

    cohort = load_split(cfg["data"], "train")
    print(describe_split(cfg["data"], "train", cohort))

    distributed = "RANK" in os.environ
    loader = build_loader(
        cfg, cohort, batch_size=t["batch_size"], num_workers=t["num_workers"], distributed=distributed
    )
    module = MAEModule(cfg)
    accum_steps = accumulation_steps(t, int(os.environ.get("WORLD_SIZE", 1)))
    run_training(
        cfg, module, loader, strategy="ddp", accumulate_grad_batches=accum_steps, gradient_clip_val=t.get("clip_grad")
    )


if __name__ == "__main__":
    main()
