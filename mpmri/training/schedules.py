import torch

def warmup_cosine_scheduler(optimizer, total_steps, warmup_steps, eta_min):
    """Linear warmup to `optimizer`'s peak lr, then cosine decay to `eta_min` -- the schedule
    every training paradigm in this repo uses.

    optimizer: optimizer already built with its peak lr set.
    total_steps: total optimizer steps this run will take.
    warmup_steps: steps of linear warmup before the cosine phase starts.
    eta_min: lr floor the cosine phase decays toward.
    -> scheduler dict, stepped once per optimizer step
    """
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-8, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps - warmup_steps, eta_min=eta_min
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )
    return {"scheduler": scheduler, "interval": "step"}
