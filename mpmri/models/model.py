import torch
import torch.nn as nn
import torch.nn.functional as F
from mpmri.models.monai_vit import ViT
from mpmri.models.rope import RotaryPositionEmbedding3D
from torch.utils.checkpoint import checkpoint


def token_coords_grid(token_grid, batch_size: int, device, dtype) -> torch.Tensor:
    """Plain token-grid index (i, j, k) of every token, batched -- no physical calibration.

    Args:
        token_grid: (gx, gy, gz) number of tokens per axis (the stem output shape).
        batch_size: Studies in the batch; every study shares the same grid, so the same
            index tensor is broadcast across them.
        device, dtype: For the output tensor.

    Returns:
        (B, N, 3) integer grid coordinates, N = gx*gy*gz, ordered to match `flatten(2)`.
    """
    axis_indices = [torch.arange(g, device=device, dtype=dtype) for g in token_grid]
    token_index = torch.stack(torch.meshgrid(*axis_indices, indexing="ij"), dim=-1)
    token_index = token_index.reshape(-1, 3)  # (N, 3)
    return token_index.unsqueeze(0).expand(batch_size, -1, -1)


def normalize_coords_box(coords: torch.Tensor) -> torch.Tensor:
    """Rescale each item's own per-axis coordinate range to [-1, 1].

    Source: DINOv3 (arXiv:2508.10104), whose RoPE box is normalized per image this way.

    coords: (B, N, 3) per-item token coordinates (grid index or mm).
    -> (B, N, 3), same shape, each item's own axis range mapped onto [-1, 1].
    """
    low = coords.amin(dim=1, keepdim=True)
    high = coords.amax(dim=1, keepdim=True)
    span = (high - low).clamp_min(1e-6)
    return (coords - low) / span * 2 - 1


def freeze_unused_cross_attention(blocks: nn.ModuleList):
    """Freeze the transformer blocks' cross-attention norms, which nothing here ever applies."""
    for block in blocks:
        for parameter in block.norm_cross_attn.parameters():
            parameter.requires_grad = False


def prepend_special_tokens(x, cls, register_tokens, missing_tokens=None):
    """Prepend CLS (and register and missing tokens, if any) to `x`.

    x: (B, N, hidden) patch tokens.
    cls: (1, 1, hidden) learned CLS parameter.
    register_tokens: (1, num_register_tokens, hidden) learned parameter, or None.
    missing_tokens: (1, n_absent_sequences, hidden) one token per absent sequence, or None.
    -> (B, 1 [+ num_register_tokens] [+ n_absent_sequences] + N, hidden)
    """
    b = x.shape[0]
    special = [cls.expand(b, -1, -1)]
    if register_tokens is not None:
        special.append(register_tokens.expand(b, -1, -1))
    if missing_tokens is not None:
        special.append(missing_tokens.expand(b, -1, -1))
    return torch.cat(special + [x], dim=1)


def special_token_rope(rope, coords, n_special):
    """RoPE cos/sin for CLS/register/missing tokens (coordinate (0,0,0), identity rotation) plus `coords`.

    rope: `RotaryPositionEmbedding3D`
    coords: (B, N, 3) patch-token coordinates, already centred.
    n_special: how many special tokens, CLS included, sit before the patch tokens.
    -> (rope_cos, rope_sin)
    """
    b = coords.shape[0]
    special_coords = torch.zeros(b, n_special, coords.shape[-1], device=coords.device, dtype=coords.dtype)
    return rope(torch.cat([special_coords, coords], dim=1))


def random_keep_idx(batch_size, n_tokens, drop_pct, device):
    """Indices of a random `1 - drop_pct` fraction of tokens, drawn independently per item.

    Source: LeVJEPA uniform random token dropping

    -> keep_idx (B, N_keep) int64
    """
    n_keep = max(1, round(n_tokens * (1 - drop_pct)))
    return torch.argsort(torch.rand(batch_size, n_tokens, device=device), dim=1)[:, :n_keep]


def gather_tokens(x, coords, keep_idx):
    """Keep only the tokens at `keep_idx`, with their coordinates.

    x: (B, N, hidden) patch tokens
    coords: (B, N, 3) coordinates aligned with `x`, or None
    keep_idx: (B, N_keep) int64
    -> (kept x (B, N_keep, hidden), kept coords or None)
    """
    x = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    if coords is not None:
        coords = torch.gather(coords, 1, keep_idx.unsqueeze(-1).expand(-1, -1, coords.shape[-1]))
    return x, coords


def run_transformer_blocks(blocks, x, rope_cos, rope_sin, gradient_checkpointing, training, attn_mask=None):
    """Run `blocks` in sequence, optionally recomputing activations in the backward pass.

    Recomputing each block's activations instead of storing them costs ~30% more time and
    roughly an order of magnitude less memory -- only worth it if a long-token run won't
    otherwise fit, hence gated by `gradient_checkpointing` (and only while `training`).

    attn_mask: (B, 1, 1, N) bool, True for keys to attend to, or None to attend to every token.
    -> final x
    """
    recompute = gradient_checkpointing and training
    for blk in blocks:
        if recompute:
            x = checkpoint(blk, x, None, attn_mask, rope_cos, rope_sin, use_reentrant=False)
        else:
            x = blk(x, attn_mask=attn_mask, rope_cos=rope_cos, rope_sin=rope_sin)
    return x


class ChannelStackStem(nn.Module):
    """One shared Conv3d over sequences stacked as channels -- the `channel_stack` stem.

    Every sequence is already resampled onto one shared grid upstream (the preset pathway), so
    they stack as input channels and go through a single patch projection -- one patch size for
    every sequence.

    normalize_coords: apply `normalize_coords_box` to the token-grid coordinates.

    Item: {"image": (B, C, X, Y, Z)} -> (tokens (B, N, hidden), coords (B, N, 3), token grid (gx, gy, gz)).
    """

    def __init__(self, in_channels, patch_size, hidden, normalize_coords=False):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.normalize_coords = normalize_coords
        self.conv = nn.Conv3d(in_channels, hidden, kernel_size=self.patch_size, stride=self.patch_size)

    def grid_coords(self, t):
        """Token-grid coordinates of a (B, hidden, gx, gy, gz) patch grid."""
        coords = token_coords_grid(t.shape[2:], t.shape[0], t.device, t.dtype)
        if self.normalize_coords:
            coords = normalize_coords_box(coords)
        return coords

    def forward(self, batch):
        t = self.conv(batch["image"])  # (B, hidden, gx, gy, gz)
        return t.flatten(2).transpose(1, 2), self.grid_coords(t), tuple(t.shape[2:])


class SequenceStem(ChannelStackStem):
    """One Conv3d per channel on the shared preset grid, every channel's tokens concatenated into one sequence.

    Each token carries its channel's learned modality vector, since tokens of different
    sequences at one location share their coordinates. A dropped sequence contributes no tokens.

    Item: {"image": (B, C, X, Y, Z), "keep": optional (n_sequences,) bool shared by the batch,
    channels past n_sequences always kept} -> (tokens (B, n_kept * N, hidden), coords, None).
    """

    def __init__(self, in_channels, patch_size, hidden, normalize_coords=False):
        super().__init__(in_channels, patch_size, hidden, normalize_coords)
        del self.conv
        self.convs = nn.ModuleList(
            [nn.Conv3d(1, hidden, kernel_size=self.patch_size, stride=self.patch_size) for _ in range(in_channels)]
        )
        self.modality = nn.Parameter(torch.empty(in_channels, hidden).normal_(std=1e-6))

    def forward(self, batch):
        image = batch["image"]
        keep = batch.get("keep")
        kept_channels = []
        for channel in range(image.shape[1]):
            if keep is None or channel >= len(keep) or keep[channel]:
                kept_channels.append(channel)
        tokens, coords = [], []
        for channel in kept_channels:
            t = self.convs[channel](image[:, channel : channel + 1])  # (B, hidden, gx, gy, gz)
            tokens.append(t.flatten(2).transpose(1, 2) + self.modality[channel])
            coords.append(self.grid_coords(t))
        return torch.cat(tokens, dim=1), torch.cat(coords, dim=1), None


def foveated_cells(view_xy, patch_sizes, radii, metric):
    """In-plane quadtree layout: a cell splits 2x2 into the next level when its centre lies within that level's radius.

    view_xy: (X, Y) view size in voxels
    patch_sizes: in-plane patch per level in voxels, coarse to fine, each half the previous
    radii: split radius per level transition in voxels, len(patch_sizes) - 1
    metric: "circle" (euclidean distance) or "square" (chebyshev distance)
    -> one list of (i, j) cells per level, indexed on that level's own token grid
    """
    coarse = patch_sizes[0]
    pending = [(i, j) for i in range(view_xy[0] // coarse) for j in range(view_xy[1] // coarse)]
    cells = []
    for level, patch in enumerate(patch_sizes):
        if level == len(patch_sizes) - 1:
            cells.append(pending)
            break
        kept, split = [], []
        for i, j in pending:
            offset_x = (i + 0.5) * patch - view_xy[0] / 2
            offset_y = (j + 0.5) * patch - view_xy[1] / 2
            if metric == "circle":
                distance = (offset_x**2 + offset_y**2) ** 0.5
            else:
                distance = max(abs(offset_x), abs(offset_y))
            if distance < radii[level]:
                split += [(2 * i + a, 2 * j + b) for a in range(2) for b in range(2)]
            else:
                kept.append((i, j))
        cells.append(kept)
        pending = split
    return cells


def ball_cells(view_size, patch_sizes, patch_d, radii, slab_size):
    """3D quadtree layout: a cell splits 2x2 in-plane when its centre lies within that level's radius, distance in 3D.

    view_size: (X, Y, Z) view size in voxels
    patch_sizes: in-plane patch per level in voxels, coarse to fine, each half the previous
    patch_d: through-plane patch depth in voxels, shared by every level
    radii: split radius per level transition in in-plane voxels, len(patch_sizes) - 1
    slab_size: through-plane extent of one slab in in-plane voxels
    -> one list of (i, j, k) cells per level, indexed on that level's own grid, k the slab
    """
    coarse = patch_sizes[0]
    n_slabs = view_size[2] // patch_d
    pending = [(i, j, k) for i in range(view_size[0] // coarse) for j in range(view_size[1] // coarse) for k in range(n_slabs)]
    cells = []
    for level, patch in enumerate(patch_sizes):
        if level == len(patch_sizes) - 1:
            cells.append(pending)
            break
        kept, split = [], []
        for i, j, k in pending:
            offset_x = (i + 0.5) * patch - view_size[0] / 2
            offset_y = (j + 0.5) * patch - view_size[1] / 2
            offset_z = (k + 0.5 - n_slabs / 2) * slab_size
            distance = (offset_x**2 + offset_y**2 + offset_z**2) ** 0.5
            if distance < radii[level]:
                split += [(2 * i + a, 2 * j + b, k) for a in range(2) for b in range(2)]
            else:
                kept.append((i, j, k))
        cells.append(kept)
        pending = split
    return cells


def mask_cells(mask, patch_sizes, patch_d, splits, margin, spacing):
    """3D quadtree layout per study: at each level the `splits` cells holding the most gland split 2x2 in-plane.

    mask: (B, 1, X, Y, Z) gland mask, above 0.5 is gland
    patch_sizes: in-plane patch per level in voxels, coarse to fine, each half the previous
    patch_d: through-plane patch depth, shared by every level
    splits: cells split per level transition, len(patch_sizes) - 1; ties go to the cell nearest the
        gland centroid, the view centre for a study without gland; None splits every cell holding
        any gland, a count per study, the batch padded with (-1, -1, -1) cells
    margin: per level transition, (mx, my, mz) mask dilation in voxels; the first one sets the centroid
    spacing: (sx, sy, sz) mm per voxel, for the centroid distance
    -> per level, (B, n_level, 3) long (i, j, k) cells on that level's own grid, k the slab
    """
    binary = (mask > 0.5).float()
    dilated = []
    for level_margin in margin:
        kernel = [2 * m + 1 for m in level_margin]
        dilated.append(F.max_pool3d(binary, kernel, stride=1, padding=list(level_margin)))
    gland = dilated[0]
    view_shape = gland.shape[2:]
    gland_voxels = gland[:, 0]
    total = gland_voxels.sum(dim=(1, 2, 3))
    centroid = []
    for axis, n in enumerate(view_shape):
        other_axes = [d for d in (1, 2, 3) if d != axis + 1]
        profile = gland_voxels.sum(dim=other_axes)
        positions = torch.arange(n, device=mask.device, dtype=gland.dtype)
        axis_centroid = profile @ positions / total.clamp_min(1)
        centroid.append(torch.where(total > 0, axis_centroid, torch.full_like(axis_centroid, (n - 1) / 2)))
    spacing = torch.tensor(spacing, device=mask.device, dtype=gland.dtype)
    centroid_mm = torch.stack(centroid, dim=1) * spacing

    coarse = patch_sizes[0]
    coarse_grid = (view_shape[0] // coarse, view_shape[1] // coarse, view_shape[2] // patch_d)
    axis_cells = [torch.arange(n, device=mask.device) for n in coarse_grid]
    all_coarse = torch.stack(torch.meshgrid(*axis_cells, indexing="ij"), dim=-1).reshape(-1, 3)
    candidates = all_coarse.expand(mask.shape[0], -1, -1)
    child_offsets = torch.tensor([[a, b, 0] for a in range(2) for b in range(2)], device=mask.device)
    split_scale = torch.tensor([2, 2, 1], device=mask.device)
    cells = []
    for level, patch in enumerate(patch_sizes):
        if level == len(patch_sizes) - 1:
            cells.append(candidates)
            break
        cell_size = torch.tensor([patch, patch, patch_d], device=mask.device, dtype=gland.dtype)
        coverage = F.avg_pool3d(dilated[level], (patch, patch, patch_d))[:, 0]
        level_grid = coverage.shape[1:]
        flat_index = (candidates[..., 0] * level_grid[1] + candidates[..., 1]) * level_grid[2] + candidates[..., 2]
        fraction = coverage.flatten(1).gather(1, flat_index.clamp_min(0))
        fraction = fraction.masked_fill(candidates[..., 0] < 0, -1)
        centre_mm = (candidates * cell_size + (cell_size - 1) / 2) * spacing
        distance = (centre_mm - centroid_mm[:, None]).norm(dim=-1)
        by_distance = distance.argsort(dim=1)
        by_fraction = fraction.gather(1, by_distance).argsort(dim=1, descending=True, stable=True)
        order = by_distance.gather(1, by_fraction)
        ranked = candidates.gather(1, order[..., None].expand(-1, -1, 3))
        if splits is None:
            n_split = (fraction.gather(1, order) > 0).sum(dim=1)
            fewest, most = int(n_split.min()), int(n_split.max())
        else:
            n_split = torch.full((mask.shape[0],), splits[level], device=mask.device)
            fewest = most = splits[level]
        position = torch.arange(ranked.shape[1], device=mask.device)
        kept_is_split = position[None, fewest:] < n_split[:, None]
        cells.append(ranked[:, fewest:].masked_fill(kept_is_split[..., None], -1))
        split_is_kept = position[None, :most] >= n_split[:, None]
        split = ranked[:, :most].masked_fill(split_is_kept[..., None], -1)
        children = split[:, :, None] * split_scale + child_offsets
        children = children.masked_fill(split_is_kept[:, :, None, None], -1)
        candidates = children.flatten(1, 2)
    return cells


class FoveatedStem(nn.Module):
    """Mixed-resolution `channel_stack` stem: one Conv3d per token size, cells picked by `foveated_cells`.

    Source: mixed-resolution tokenization, Ronen et al. CVPRW 2023 (arXiv:2304.00287).
    """

    def __init__(self, in_channels, hidden, view_size, patch_sizes, patch_d, radii, metric, uniform_patch, normalize_coords=False, per_sequence=False, splits=None, margin_mm=0, spacing=None):
        super().__init__()
        self.view_size = tuple(view_size)
        self.patch_sizes = list(patch_sizes)
        self.patch_d = patch_d
        self.uniform_level = self.patch_sizes.index(uniform_patch)
        self.normalize_coords = normalize_coords
        self.per_sequence = per_sequence
        self.metric = metric
        if metric == "mask":
            in_channels -= 1
            self.splits = None if splits is None else list(splits)
            self.spacing = list(spacing)
            level_margins_mm = [margin_mm] * (len(self.patch_sizes) - 1) if isinstance(margin_mm, (int, float)) else list(margin_mm)
            self.margin = [[round(mm / s) for s in spacing] for mm in level_margins_mm]
        if per_sequence:
            self.sequence_convs = nn.ModuleList()
            for _ in range(in_channels):
                level_convs = [nn.Conv3d(1, hidden, kernel_size=(p, p, patch_d), stride=(p, p, patch_d)) for p in self.patch_sizes]
                self.sequence_convs.append(nn.ModuleList(level_convs))
            self.modality = nn.Parameter(torch.empty(in_channels, hidden).normal_(std=1e-6))
        else:
            self.convs = nn.ModuleList(
                [nn.Conv3d(in_channels, hidden, kernel_size=(p, p, patch_d), stride=(p, p, patch_d)) for p in self.patch_sizes]
            )
        if metric == "mask":
            return
        if metric == "ball":
            slab_size = patch_d * spacing[2] / spacing[0]
            for level, level_cells in enumerate(ball_cells(self.view_size, self.patch_sizes, patch_d, radii, slab_size)):
                self.register_buffer(f"layout_{level}", torch.tensor(level_cells, dtype=torch.long).reshape(-1, 3), persistent=False)
            return

        cells = foveated_cells(self.view_size[:2], self.patch_sizes, radii, metric)
        n_slabs = self.view_size[2] // patch_d
        finest = self.patch_sizes[-1]
        coords = []
        for level, level_cells in enumerate(cells):
            cell_index = torch.tensor(level_cells, dtype=torch.long).reshape(-1, 2)
            self.register_buffer(f"cells_{level}", cell_index, persistent=False)
            scale = self.patch_sizes[level] / finest
            for i, j in level_cells:
                for k in range(n_slabs):
                    coords.append(((i + 0.5) * scale, (j + 0.5) * scale, k))
        self.register_buffer("coords", torch.tensor(coords, dtype=torch.float32), persistent=False)

    def token_cells(self, batch):
        """Every foveated token's cell, in the order `tokenize` emits them, for a `view_size` batch.

        batch: {"image": (B, C, X, Y, Z)}, gland mask last for "mask"
        -> per level, (B, n_level, 3) long (i, j, k) cells on that level's own grid, k the slab
        """
        image = batch["image"]
        if self.metric == "mask":
            return mask_cells(image[:, -1:], self.patch_sizes, self.patch_d, self.splits, self.margin, self.spacing)
        if self.metric == "ball":
            return [getattr(self, f"layout_{level}").expand(image.shape[0], -1, -1) for level in range(len(self.patch_sizes))]
        n_slabs = self.view_size[2] // self.patch_d
        slabs = torch.arange(n_slabs, device=image.device)
        cells = []
        for level in range(len(self.patch_sizes)):
            in_plane = getattr(self, f"cells_{level}")
            in_plane_per_slab = in_plane[:, None, :].expand(-1, n_slabs, -1)
            slab_per_cell = slabs[None, :, None].expand(len(in_plane), -1, -1)
            level_cells = torch.cat([in_plane_per_slab, slab_per_cell], dim=-1).reshape(-1, 3)
            cells.append(level_cells.expand(image.shape[0], -1, -1))
        return cells

    def tokenize(self, image, convs, layout=None):
        """Foveated tokens of a `view_size` image, or a uniform grid at `uniform_patch` otherwise.

        image: (B, C, X, Y, Z), C matching `convs`' input channels
        convs: one Conv3d per level
        layout: per-study cells from `mask_cells`, or None for the fixed layout
        -> (tokens (B, N, hidden), coords (B, N, 3), token grid or None, (B, N) bool real tokens or
            None when nothing is padding or on meta); padding sits after each study's real tokens
        """
        if tuple(image.shape[2:]) != self.view_size:
            t = convs[self.uniform_level](image)
            grid = tuple(t.shape[2:])
            coords = token_coords_grid(grid, t.shape[0], t.device, t.dtype)
            return t.flatten(2).transpose(1, 2), coords, grid, None
        if layout is not None:
            finest = self.patch_sizes[-1]
            per_level, coords, valid = [], [], []
            for level, (conv, cells) in enumerate(zip(convs, layout)):
                level_grid = conv(image)
                grid_shape = level_grid.shape[2:]
                in_view = cells.clamp_min(0)
                flat_index = (in_view[..., 0] * grid_shape[1] + in_view[..., 1]) * grid_shape[2] + in_view[..., 2]
                gather_index = flat_index[:, None].expand(-1, level_grid.shape[1], -1)
                per_level.append(level_grid.flatten(2).gather(2, gather_index).transpose(1, 2))
                scale = self.patch_sizes[level] / finest
                in_plane = (in_view[..., :2] + 0.5) * scale
                coords.append(torch.cat([in_plane, in_view[..., 2:]], dim=-1))
                valid.append(cells[..., 0] >= 0)
            tokens = torch.cat(per_level, dim=1)
            coords = torch.cat(coords, dim=1).to(tokens.dtype)
            valid = torch.cat(valid, dim=1)
            if valid.is_meta or bool(valid.all()):
                return tokens, coords, None, None
            longest = int(valid.sum(dim=1).max())
            order = (~valid).to(torch.uint8).argsort(dim=1, stable=True)[:, :longest]
            tokens = tokens.gather(1, order[..., None].expand(-1, -1, tokens.shape[-1]))
            coords = coords.gather(1, order[..., None].expand(-1, -1, coords.shape[-1]))
            return tokens, coords, None, valid.gather(1, order)
        per_level = []
        for level, conv in enumerate(convs):
            cells = getattr(self, f"cells_{level}")
            level_grid = conv(image)
            picked = level_grid[:, :, cells[:, 0], cells[:, 1], :]
            per_level.append(picked.permute(0, 2, 3, 1).flatten(1, 2))
        tokens = torch.cat(per_level, dim=1)
        coords = self.coords.to(tokens.dtype).expand(tokens.shape[0], -1, -1)
        return tokens, coords, None, None

    def forward(self, batch):
        image = batch["image"]
        layout = None
        if self.metric == "mask":
            mask = image[:, -1:]
            image = image[:, :-1]
            if tuple(image.shape[2:]) == self.view_size:
                layout = mask_cells(mask, self.patch_sizes, self.patch_d, self.splits, self.margin, self.spacing)
        if self.metric == "ball" and tuple(image.shape[2:]) == self.view_size:
            layout = self.token_cells(batch)
        if self.per_sequence:
            keep = batch.get("keep")
            tokens, coords, valid = [], [], []
            for channel in range(image.shape[1]):
                if keep is not None and channel < len(keep) and not keep[channel]:
                    continue
                channel_tokens, channel_coords, _, channel_valid = self.tokenize(image[:, channel : channel + 1], self.sequence_convs[channel], layout)
                tokens.append(channel_tokens + self.modality[channel])
                coords.append(channel_coords)
                valid.append(channel_valid)
            tokens = torch.cat(tokens, dim=1)
            coords = torch.cat(coords, dim=1)
            valid = None if valid[0] is None else torch.cat(valid, dim=1)
            grid = None
        else:
            tokens, coords, grid, valid = self.tokenize(image, self.convs, layout)
        if self.normalize_coords:
            coords = normalize_coords_box(coords)
        batch["token_valid"] = valid
        return tokens, coords, grid


class Encoder(nn.Module):
    """ViT encoder: `stem` (images -> tokens + token-grid coords), 3D RoPE on those coords, and a
    transformer stack.
    """

    def __init__(
        self,
        stem: nn.Module,
        hidden: int = 768,
        layers: int = 12,
        heads: int = 12,
        mlp_dim: int = 3072,
        gradient_checkpointing: bool = False,
        num_register_tokens: int = 0,
        token_drop_pct: float = 0.0,
        missing_token: bool = False,
    ):
        super().__init__()
        self.stem = stem
        self.gradient_checkpointing = gradient_checkpointing
        self.token_drop_pct = token_drop_pct
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.num_register_tokens = num_register_tokens
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, hidden))
            if num_register_tokens > 0
            else None
        )
        self.missing_token = nn.Parameter(torch.empty(1, hidden).normal_(std=1e-6)) if missing_token else None
        self.mask_token = nn.Parameter(torch.zeros(1, hidden))

        self.rope = RotaryPositionEmbedding3D(hidden // heads)

        vit = ViT(
            in_channels=1,
            img_size=(96, 96, 96),
            patch_size=(16, 16, 16),
            hidden_size=hidden,
            mlp_dim=mlp_dim,
            num_layers=layers,
            num_heads=heads,
            classification=False,
        )
        self.blocks = vit.blocks
        self.norm = vit.norm
        freeze_unused_cross_attention(self.blocks)

    def embed(self, batch: dict, mask: torch.Tensor = None, keep_idx: torch.Tensor = None):
        """Everything before the transformer stack: stem, mask token, positional information.

        batch: whatever `self.stem` expects.
        mask: (B, N) bool, patches swapped for `mask_token`, or None.
        keep_idx: (B, N_keep) patch indices to encode (MAE's visible patches), or None for all.
        -> (tokens (B, n_special + N, hidden), rope_cos, rope_sin, token grid or None, n_special:
            CLS + registers + missing tokens of the sequences absent from `batch["keep"]`)
        """
        x, coords, grid = self.stem(batch)

        if keep_idx is None and self.token_drop_pct and self.training and mask is None:
            keep_idx = random_keep_idx(x.shape[0], x.shape[1], self.token_drop_pct, x.device)
        if keep_idx is not None:
            x, coords = gather_tokens(x, coords, keep_idx)

        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)

        keep = batch.get("keep")
        missing_tokens = None
        if self.missing_token is not None and keep is not None:
            absent_modality = self.stem.modality[: len(keep)][~keep]
            missing_tokens = (absent_modality + self.missing_token)[None]
        n_patches = x.shape[1]
        x = prepend_special_tokens(x, self.cls, self.register_tokens, missing_tokens)
        n_special = x.shape[1] - n_patches

        valid = batch.get("token_valid")
        if valid is None:
            centre = coords.mean(dim=1, keepdim=True)
        else:
            weights = valid[..., None].to(coords.dtype)
            centre = (coords * weights).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True)
        coords = coords - centre
        rope_cos, rope_sin = special_token_rope(self.rope, coords, n_special)

        return x, rope_cos, rope_sin, grid, n_special

    def forward(self, batch: dict, mask: torch.Tensor = None, keep_idx: torch.Tensor = None):
        """CLS and patch tokens; a padded stem's padding slots return the mean of that study's real tokens.

        batch/mask/keep_idx: see `embed`; a stem may add "token_valid", (B, N) bool real tokens, to `batch`
        -> (CLS (B, hidden), patch tokens (B, N, hidden)), so a plain token mean equals the mean over real tokens
        """
        x, rope_cos, rope_sin, _, n_special = self.embed(batch, mask, keep_idx)
        valid = batch.get("token_valid")
        attn_mask = None
        if valid is not None:
            special = valid.new_ones(valid.shape[0], n_special)
            attn_mask = torch.cat([special, valid], dim=1)[:, None, None, :]
        x = run_transformer_blocks(
            self.blocks, x, rope_cos, rope_sin, self.gradient_checkpointing, self.training, attn_mask=attn_mask
        )
        x = self.norm(x)

        patch_tokens = x[:, n_special:]
        if valid is not None:
            weights = valid[..., None].to(patch_tokens.dtype)
            real_mean = (patch_tokens * weights).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True)
            patch_tokens = torch.where(valid[..., None], patch_tokens, real_mean)
        return x[:, 0], patch_tokens
