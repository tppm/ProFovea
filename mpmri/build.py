import torch
from torch.utils.data import DataLoader, get_worker_info

from mpmri.data import MultiCropStudies, ProstateMPPreset
from mpmri.models.registry import BACKBONES


def _seed_augmentation_worker(_worker_id: int):
    """Give each dataloader worker its own augmentation RNG stream."""
    get_worker_info().dataset.transform.set_random_state(torch.initial_seed() % 2**32)


def build_loader(
    cfg: dict,
    df,
    batch_size: int,
    num_workers: int = 8,
    distributed: bool = False,
    view_transform=None,
) -> DataLoader:
    """DataLoader over the preset pathway's fixed grid, plain batching.

    Preprocessing (3 NIfTI loads + two resamples per study) costs far more than the GPU step,
    so it must run in worker processes or the GPU sits idle waiting on it.
    """
    # Workers stay alive between epochs; each prefetches 4 batches so the GPU never waits.
    loading = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers else None,
    )

    dataset = ProstateMPPreset(cfg, df, cfg.get("train", {}).get("optional_sequences", ()))
    if view_transform is not None:
        dataset = MultiCropStudies(dataset, view_transform)
        loading["worker_init_fn"] = _seed_augmentation_worker if num_workers else None
        if num_workers:
            loading["prefetch_factor"] = 3

    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=distributed, **loading)


def build_model(cfg: dict):
    """Encoder for the configured pathway, with the architecture the config was trained under."""
    return BACKBONES[cfg["pathway"]](cfg)
