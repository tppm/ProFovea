import sys
from pathlib import Path

import torch
from torch import nn

PROFOUND_ROOT = Path(__file__).resolve().parent.parent.parent / "ProFound"
sys.path.insert(0, str(PROFOUND_ROOT))

from models.convnextv2 import convnextv2_tiny, remap_checkpoint_keys, load_state_dict


class ProFoundEncoder(nn.Module):
    """ProFound's dense ConvNeXtV2-tiny encoder, read out as one embedding per study.
    
    Source: architecture and checkpoint remap logic from ProFound (github.com/pipiwang/ProFound),
    models/convnextv2.py.
    """

    def __init__(self, cfg, checkpoint_path, device="cpu"):
        """Build the tiny ConvNeXtV2 encoder and optionally load ProFound-alpha's weights."""
        super().__init__()
        self.encoder = convnextv2_tiny(in_chans=3)
        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state_dict = remap_checkpoint_keys(checkpoint)
            load_state_dict(self.encoder, state_dict)

    def forward(self, batch):
        """Encode one batch of aligned, stacked studies in ProFound's own (D, H, W) axis order.

        Source: `read()` in ProFound's dataset/dataset_cls.py (demo branch), `transpose([2, 1, 0])` to DHW.

        batch: {"image": (B, 3, X, Y, Z)}
        -> (pooled (B, hidden), patch tokens (B, N, hidden) in (X, Y, Z) flatten order)
        """
        image_dhw = batch["image"].permute(0, 1, 4, 3, 2)
        pooled, hidden_states = self.encoder(image_dhw, ret_hids=True)
        feature_map_xyz = hidden_states[-1].permute(0, 1, 4, 3, 2)
        patch_tokens = feature_map_xyz.flatten(2).transpose(1, 2)
        return pooled, patch_tokens
