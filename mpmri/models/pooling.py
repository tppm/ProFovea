import torch
import torch.nn as nn

from mpmri.models.registry import BACKBONES


class PoolBackbone(nn.Module):
    """Encoder wrapper exposing (CLS embedding, patch tokens).

    The encoder carries a real CLS token (index 0), so an image-level loss can use that instead
    of mean-pooling it together with the patch tokens.
    """

    def __init__(self, cfg):
        super().__init__()
        self.encoder = BACKBONES[cfg["pathway"]](cfg)

    def forward(self, view, mask=None):
        return self.encoder(view, mask=mask)


def concat_views(views):
    """Stack a list of same-shaped {"image": (B, C, X, Y, Z)} views into one model input, batching along dim 0."""
    if "keep" in views[0]:
        return {"image": torch.cat([view["image"] for view in views]), "keep": torch.cat([view["keep"] for view in views])}
    return {"image": torch.cat([view["image"] for view in views])}


def view_groups(views):
    """Split views into groups that can share one backbone call (same tensor shape).

    Grouped by spatial shape, so a smaller `preset.local_size` gets two calls and the default of
    equal-sized locals still gets one. The globals' group is always first (they are views 0-1, and
    dict order is insertion order).
    """
    grouped = {}
    for view in views:
        grouped.setdefault(tuple(view["image"].shape[1:]), []).append(view)
    return list(grouped.values())
