import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mpmri.data.common import build_augment
from mpmri.models.model import freeze_unused_cross_attention, normalize_coords_box, run_transformer_blocks, token_coords_grid
from mpmri.models.monai_vit import ViT
from mpmri.models.registry import build_channel_stack_encoder
from mpmri.models.rope import RotaryPositionEmbedding3D


class SingleViewTransform:
    """One augmented view per study: the preset image with the config's base augmentation applied."""

    def __init__(self, augment):
        self.augment = augment

    def __call__(self, batch):
        augmented = torch.stack([torch.as_tensor(self.augment(image)) for image in batch["image"]])
        return {"image": augmented}


def build_mae_transform(cfg):
    """`SingleViewTransform` over `cfg["aug"]["base"]`."""
    return SingleViewTransform(build_augment(cfg["aug"]["base"]))


def patchify(image, patch_size):
    """Non-overlapping patches of `image`, same token order as `PatchEmbeddingBlock`'s conv
    projection (`MaskedAutoEncoderViT`'s own patch embedding).

    image: (B, C, X, Y, Z).
    patch_size: (px, py, pz) voxels per patch.
    -> (B, N, C*px*py*pz), N = (X/px)*(Y/py)*(Z/pz)
    """
    batch, channels = image.shape[:2]
    px, py, pz = patch_size
    unfolded = image.unfold(2, px, px).unfold(3, py, py).unfold(4, pz, pz)  # (B, C, gx, gy, gz, px, py, pz)
    grid = unfolded.shape[2:5]
    patches = unfolded.permute(0, 2, 3, 4, 1, 5, 6, 7)  # (B, gx, gy, gz, C, px, py, pz)
    return patches.reshape(batch, grid[0] * grid[1] * grid[2], channels * px * py * pz)


def normalize_patches(patches, eps=1e-6):
    """Per-patch mean/std normalization of the reconstruction target.

    Source: He et al., Masked Autoencoders Are Scalable Vision Learners

    patches: (B, N, patch_dim).
    -> (B, N, patch_dim), normalized.
    """
    mean = patches.mean(dim=-1, keepdim=True)
    var = patches.var(dim=-1, keepdim=True)
    return (patches - mean) / (var + eps).sqrt()


class MAE(nn.Module):
    """Masked autoencoder on the shared ViT `Encoder`: encodes only the visible patches, a light decoder predicts the masked ones.

    Source: He et al., Masked Autoencoders Are Scalable Vision Learners (arXiv:2111.06377); decoder
    positions are RoPE on the token grid (box-normalized when the encoder's are) instead of fixed sin-cos.

    cfg: composed config; reads `sequences`, `patch.t2`, `masking.masking_ratio`, `train.decoder_*`, `model.stem`
        (per_sequence: one token per sequence and cell, each reconstructing its own sequence's patch)
    """

    def __init__(self, cfg):
        super().__init__()
        t = cfg["train"]
        self.patch_size = tuple(cfg["patch"]["t2"])
        self.masking_ratio = cfg["masking"]["masking_ratio"]
        in_channels = len(cfg["sequences"])
        self.per_sequence = cfg["model"].get("stem") == "per_sequence"
        self.encoder = build_channel_stack_encoder(cfg, in_channels)
        self.encoder.mask_token.requires_grad_(False)

        self.decoder_embed = nn.Linear(t["hidden"], t["decoder_hidden"])
        self.mask_token = nn.Parameter(torch.zeros(1, 1, t["decoder_hidden"]))
        nn.init.normal_(self.mask_token, std=0.02)
        if self.per_sequence:
            self.decoder_modality = nn.Parameter(torch.zeros(in_channels, t["decoder_hidden"]))
            nn.init.normal_(self.decoder_modality, std=0.02)
        self.decoder_rope = RotaryPositionEmbedding3D(t["decoder_hidden"] // t["decoder_heads"])
        decoder = ViT(
            in_channels=1,
            img_size=(96, 96, 96),
            patch_size=(16, 16, 16),
            hidden_size=t["decoder_hidden"],
            mlp_dim=t["decoder_mlp_dim"],
            num_layers=t["decoder_layers"],
            num_heads=t["decoder_heads"],
            classification=False,
        )
        self.decoder_blocks = decoder.blocks
        self.decoder_norm = decoder.norm
        freeze_unused_cross_attention(self.decoder_blocks)
        channels_per_token = 1 if self.per_sequence else in_channels
        self.decoder_pred = nn.Linear(t["decoder_hidden"], channels_per_token * math.prod(self.patch_size))

    def forward(self, image):
        """image: (B, C, X, Y, Z) -> (predicted patches (B, N, C*px*py*pz), mask (B, N), 1.0 = masked)

        per_sequence stem: N = C * cells, sequence-major, each patch px*py*pz of one sequence
        """
        batch_size, n_sequences = image.shape[:2]
        grid = tuple(size // patch for size, patch in zip(image.shape[2:], self.patch_size))
        n_cells = math.prod(grid)
        n_tokens = n_cells * n_sequences if self.per_sequence else n_cells
        n_visible = round(n_tokens * (1 - self.masking_ratio))
        shuffled = torch.argsort(torch.rand(batch_size, n_tokens, device=image.device), dim=1)
        visible_idx = shuffled[:, :n_visible]

        _, visible_tokens = self.encoder({"image": image}, keep_idx=visible_idx)
        visible_embedded = self.decoder_embed(visible_tokens)
        hidden = visible_embedded.shape[-1]
        mask_tokens = self.mask_token.to(visible_embedded.dtype).expand(batch_size, n_tokens, hidden)
        scatter_idx = visible_idx.unsqueeze(-1).expand(-1, -1, hidden)
        tokens = mask_tokens.scatter(1, scatter_idx, visible_embedded)

        coords = token_coords_grid(grid, batch_size, image.device, tokens.dtype)
        if self.per_sequence:
            modality = self.decoder_modality.to(tokens.dtype).repeat_interleave(n_cells, dim=0)
            tokens = tokens + modality
            coords = coords.repeat(1, n_sequences, 1)
        if self.encoder.stem.normalize_coords:
            coords = normalize_coords_box(coords)
        coords = coords - coords.mean(dim=1, keepdim=True)
        rope_cos, rope_sin = self.decoder_rope(coords)
        tokens = run_transformer_blocks(self.decoder_blocks, tokens, rope_cos, rope_sin, False, self.training)
        predicted = self.decoder_pred(self.decoder_norm(tokens))

        mask = torch.ones(batch_size, n_tokens, device=image.device)
        mask = mask.scatter(1, visible_idx, 0.0)
        return predicted, mask


def sequence_patchify(image, patch_size):
    """Patches of every sequence separately, in `SequenceStem`'s sequence-major token order.

    image: (B, C, X, Y, Z)
    patch_size: (px, py, pz) voxels per patch
    -> (B, C*N, px*py*pz)
    """
    batch, channels = image.shape[:2]
    single_channel = image.flatten(0, 1).unsqueeze(1)
    patches = patchify(single_channel, patch_size)
    return patches.reshape(batch, channels * patches.shape[1], patches.shape[2])


def mae_loss(predicted, target, mask):
    """Mean squared error between predicted and (per-patch normalized) target pixels, at masked
    positions only.

    predicted: (B, N, patch_dim).
    target: (B, N, patch_dim).
    mask: (B, N), 1.0 at masked/target positions (`MaskedAutoEncoderViT`'s own convention).
    -> scalar
    """
    mask = mask.bool()
    return F.mse_loss(predicted[mask], target[mask])
