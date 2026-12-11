import os

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from mpmri.build import build_loader
from mpmri.data import describe_split, load_split
from mpmri.pretraining.lejepa import (
    LeJEPA,
    SIGReg,
    build_lejepa_transform,
    knockout_sequences,
    lejepa_loss,
    power_rates,
    scores_from_subset_errors,
    sequence_shapley,
    shapko_rates,
    shapley_skew,
    subset_error_sums,
    subset_gains,
    subset_scores,
    view_alignment,
)
from mpmri.training.common import accumulation_steps, clip_and_log_grad_norm, log_encoder_cost, run_training, scaled_peak_lr
from mpmri.training.param_groups import decay_undecay_split
from mpmri.training.schedules import warmup_cosine_scheduler

UNDECAYED_TOKENS = {"cls", "mask_token"}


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


class LeJEPAModule(pl.LightningModule):
    """LeJEPA training as a `LightningModule`: `Trainer` owns the epoch loop, DDP, and precision;
    this class owns only the model, the per-step objective, and its own optimizer/scheduler.
    """

    def __init__(self, cfg, val_loader=None):
        super().__init__()
        self.cfg = cfg
        self.val_loader = val_loader
        self.knockout = cfg["train"].get("knockout")
        if self.knockout:
            n_sequences = len(cfg["sequences"])
            self.base_rate = self.knockout.get("base_rate", 1 - 0.5 ** (1 / n_sequences))
            self.register_buffer("knockout_rates", torch.full((n_sequences,), self.base_rate))
            if self.knockout.get("rate_map") == "power":
                self.register_buffer("shapley_smoothed", torch.full((n_sequences,), 1 / n_sequences))
            if self.knockout.get("rate_map") in ("zscore", "synergy"):
                self.register_buffer("skew_smoothed", torch.zeros(n_sequences))
            if self.knockout.get("mean_controller"):
                self.register_buffer("mean_rate", torch.tensor(self.base_rate))
            if self.knockout["mode"] == "shapko_loss":
                self.register_buffer("subset_error_totals", torch.zeros(2**n_sequences))
                self.register_buffer("subset_counts", torch.zeros(2**n_sequences))
                self.subset_step = 0
        t = cfg["train"]
        self.model = LeJEPA(
            cfg,
            hidden=t["hidden"],
            proj_dim=t["proj_dim"],
            proj_hidden=t["proj_hidden_dim"],
        )
        self.sigreg = SIGReg(num_slices=t["num_slices"], reference_batch=t.get("sigreg_reference_batch", 128))
        self.n_global_views = t["n_global_views"]
        self.drop_tokens = cfg["model"].get("stem") == "per_sequence"

    def on_train_epoch_start(self):
        """Every `every_epochs` epochs after `warmup_epochs`, re-set the knockout rates from each
        sequence's Shapley share of the full backbone embedding on the held-out split.

        Source: ShapKO, arXiv:2607.09884, with its labelled task metric swapped for `subset_scores`.
        """
        if not self.knockout or self.knockout["mode"] != "shapko":
            return
        k = self.knockout
        epochs_since_warmup = self.current_epoch - k["warmup_epochs"]
        if epochs_since_warmup < 0 or epochs_since_warmup % k["every_epochs"]:
            return

        backbone = self.model.backbone
        backbone.eval()
        n_sequences = len(self.knockout_rates)
        scores = subset_scores(
            backbone, self.val_loader, n_sequences, self.device, k.get("value", "r2"), self.drop_tokens
        )
        backbone.train()
        self.set_rates(sequence_shapley(scores, n_sequences), scores)

    def set_rates(self, shapley, scores):
        """Move the knockout rates towards those the rate map (`shapko_rates`, `power_rates` or `shapley_skew`) gives.

        shapley: (n_sequences,) Shapley values, in channel order
        scores: {frozenset of kept channel indices: v(S)} the Shapley values come from
        """
        k = self.knockout
        synergy, leave_one_out = subset_gains(scores, len(shapley))
        loo_ratio = leave_one_out / max(synergy, 1e-8)
        self.log("knockout/synergy", synergy, on_step=False, on_epoch=True)
        self.log("knockout/leave_one_out", leave_one_out, on_step=False, on_epoch=True)
        self.log("knockout/loo_ratio", loo_ratio, on_step=False, on_epoch=True)
        mean_rate = self.base_rate
        if k.get("mean_controller"):
            controller = k["mean_controller"]
            step = controller["step_size"] * (loo_ratio - controller["target_ratio"])
            self.mean_rate.copy_((self.mean_rate + step).clamp(k["rate_min"], k["rate_max"]))
            mean_rate = self.mean_rate
            self.log("knockout/mean_rate", self.mean_rate, on_step=False, on_epoch=True)
        if k.get("rate_map") == "power":
            shapley_gap = shapley.to(self.device) - self.shapley_smoothed
            self.shapley_smoothed.copy_(self.shapley_smoothed + k["shapley_smoothing"] * shapley_gap)
            rates = power_rates(self.shapley_smoothed, mean_rate, k["gamma"], k["floor_mix"])
        elif k.get("rate_map") in ("zscore", "synergy"):
            skew = shapley_skew(shapley.to(self.device), synergy, k["rate_map"])
            self.skew_smoothed.copy_(self.skew_smoothed + k["skew_smoothing"] * (skew - self.skew_smoothed))
            rates = (mean_rate * (1 + k["skew"] * self.skew_smoothed)).clamp(k["rate_min"], k["rate_max"])
        else:
            rates = shapko_rates(
                shapley, self.base_rate, k["delta"], k["rate_min"], k["rate_max"], k.get("conserve_rate", False)
            )
        gap_to_target = rates.to(self.device) - self.knockout_rates
        self.knockout_rates.copy_(self.knockout_rates + k["rate_smoothing"] * gap_to_target)
        for seq, value in zip(self.cfg["sequences"], shapley):
            self.log(f"knockout/shapley_{seq}", value.item(), on_step=False, on_epoch=True)

    def track_subset_errors(self, embeddings, keeps):
        """Add this micro-batch's per-subset local-view errors to running totals that halve every
        `halflife_steps` optimizer steps; every `every_steps` steps after `warmup_steps`, re-set the
        rates from the Shapley values of v(S) = 1 - mean error of the views keeping S.

        embeddings: (V, B, hidden) backbone embeddings of the knocked-out views
        keeps: per view, (B, n_sequences) kept mask from `knockout_sequences`
        """
        k = self.knockout
        if self.global_step != self.subset_step:
            self.subset_step = self.global_step
            decay = 0.5 ** (1 / k["halflife_steps"])
            self.subset_error_totals.mul_(decay)
            self.subset_counts.mul_(decay)
            steps_since_warmup = self.global_step - k["warmup_steps"]
            if steps_since_warmup >= 0 and steps_since_warmup % k["every_steps"] == 0:
                scores = scores_from_subset_errors(self.subset_error_totals, self.subset_counts)
                self.set_rates(sequence_shapley(scores, len(self.knockout_rates)), scores)
        error_sums, counts = subset_error_sums(embeddings.detach().float(), keeps, self.n_global_views)
        self.subset_error_totals += error_sums
        self.subset_counts += counts

    def training_step(self, batch, batch_idx):
        t = self.cfg["train"]
        views = [{"image": view.float()} for view in batch["views"]]
        present = batch.get("present")
        if self.knockout:
            views, keeps = knockout_sequences(views, self.knockout_rates, self.drop_tokens, present)
        elif present is not None:
            no_knockout = torch.zeros(len(self.cfg["sequences"]), device=self.device)
            views, keeps = knockout_sequences(views, no_knockout, self.drop_tokens, present)
        embeddings, projections = self.model(views)
        if self.knockout and self.knockout["mode"] == "shapko_loss":
            self.track_subset_errors(embeddings, keeps)
        loss, prediction, regularization = lejepa_loss(
            projections.float(), self.sigreg, self.n_global_views, t["lambd"]
        )
        terms = {"prediction": prediction, "sigreg": regularization}
        with torch.no_grad():
            spread = projections[0].std(dim=0, unbiased=False).mean()
            same_study, shuffled = view_alignment(projections)

        batch_size = t["batch_size"]
        if self.knockout:
            for seq, rate in zip(self.cfg["sequences"], self.knockout_rates):
                self.log(f"knockout/rate_{seq}", rate, on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("loss/step", loss, on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("loss/epoch", loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        for name, value in terms.items():
            self.log(f"loss/{name}_epoch", value, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("embedding_spread/epoch", spread, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("alignment/same_study_epoch", same_study, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("alignment/shuffled_epoch", shuffled, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("lr/step", self.lr_schedulers().get_last_lr()[0], on_step=True, on_epoch=False, batch_size=batch_size)
        return loss

    def configure_optimizers(self):
        """AdamW at `scaled_peak_lr`, then warmup+cosine.

        train.lr_scaling: `LR_SCALING_EXPONENTS` key, default "sqrt" (DINOv3's rule for AdamW)
        train.warmup_steps: warmup length in optimizer steps, independent of batch size
        -> Lightning optimizer/scheduler dict
        """
        t = self.cfg["train"]
        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = t["warmup_steps"]
        lr = scaled_peak_lr(self, warmup_steps)
        log_encoder_cost(self, self.model.backbone.encoder)

        betas = tuple(t.get("betas", (0.9, 0.999)))
        opt = torch.optim.AdamW(param_groups(self.model, t["weight_decay"]), lr=lr, betas=betas)
        return {
            "optimizer": opt,
            "lr_scheduler": warmup_cosine_scheduler(opt, total_steps, warmup_steps, eta_min=lr / 1000),
        }

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        clip_and_log_grad_norm(self, self.cfg["train"].get("grad_clip", 1.0))


@hydra.main(config_path="../conf", config_name="train_lejepa", version_base=None)
def main(cfg):
    OmegaConf.to_container(cfg, throw_on_missing=True)
    torch.set_float32_matmul_precision("high")
    t = cfg["train"]

    cohort = load_split(cfg["data"], "train")
    print(describe_split(cfg["data"], "train", cohort))

    distributed = "RANK" in os.environ
    loader = build_loader(
        cfg, cohort, batch_size=t["batch_size"], num_workers=t["num_workers"], distributed=distributed,
        view_transform=build_lejepa_transform(cfg),
    )

    val_loader = None
    knockout = t.get("knockout")
    if knockout and knockout["mode"] == "shapko":
        val_cohort = load_split(cfg["data"], "val")
        print(describe_split(cfg["data"], "val", val_cohort))
        val_loader = build_loader(cfg, val_cohort, batch_size=t["batch_size"], num_workers=4)

    module = LeJEPAModule(cfg, val_loader=val_loader)
    accum_steps = accumulation_steps(t, int(os.environ.get("WORLD_SIZE", 1)))
    run_training(cfg, module, loader, strategy="ddp", accumulate_grad_batches=accum_steps)


if __name__ == "__main__":
    main()
