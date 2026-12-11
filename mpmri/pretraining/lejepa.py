from itertools import combinations
from math import factorial
import torch
import torch.distributed as dist
import torch.distributed.nn
import torch.nn as nn
import torch.nn.functional as F

from mpmri.models.pooling import PoolBackbone, concat_views, view_groups
from mpmri.pretraining.dino import build_transform


def _all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum `x` across ranks, keeping it differentiable; a no-op when not running under DDP."""
    if dist.is_available() and dist.is_initialized():
        return torch.distributed.nn.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


def _world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization: how far the embeddings are from N(0, I).

    reference_batch: fixed sample-size factor on the test statistic, in place of the actual global
        batch, so the regularizer's weight against the prediction loss does not grow with batch size
    """

    def __init__(self, num_slices=1024, n_points=17, t_max=3.0, reference_batch=128):
        super().__init__()
        assert n_points % 2 == 1
        self.num_slices = num_slices
        self.reference_batch = reference_batch

        knots = torch.linspace(0, t_max, n_points)
        spacing = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * spacing)  # doubled: t < 0 mirrors t > 0
        weights[[0, -1]] = spacing  # except the two endpoints
        phi = (-knots.square() / 2).exp()  # standard normal characteristic function

        self.register_buffer("knots", knots)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)  # phi(t) is also the integration window
        self.register_buffer("draw", torch.zeros((), dtype=torch.long))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Test statistic for one view's embeddings.

        Args:
            embeddings: (B, D) projector output for a single view.

        Returns:
            Scalar statistic, zero only when the embeddings are exactly standard normal.
        """
        with torch.no_grad():
            generator = torch.Generator(device=embeddings.device)
            generator.manual_seed(int(self.draw))
            directions = torch.randn(
                embeddings.shape[1], self.num_slices, device=embeddings.device, generator=generator
            )
            directions /= directions.norm(p=2, dim=0)
            self.draw += 1  # new directions every step

        projected = embeddings @ directions  # (B, num_slices)
        knot_values = projected.unsqueeze(-1) * self.knots  # (B, num_slices, n_points)

        world_size = _world_size()
        cos_mean = _all_reduce_sum(knot_values.cos().mean(0)) / world_size
        sin_mean = _all_reduce_sum(knot_values.sin().mean(0)) / world_size

        error = (cos_mean - self.phi).square() + sin_mean.square()  # (num_slices, n_points)
        statistic = (error @ self.weights) * self.reference_batch
        return statistic.mean()


def projector_head(hidden, proj_hidden, proj_dim):
    """3-layer MLP projector, LayerNorm/GELU (BatchNorm would couple the small batch's studies).

    -> nn.Sequential, hidden -> proj_dim
    """
    return nn.Sequential(
        nn.Linear(hidden, proj_hidden),
        nn.LayerNorm(proj_hidden),
        nn.GELU(),
        nn.Linear(proj_hidden, proj_hidden),
        nn.LayerNorm(proj_hidden),
        nn.GELU(),
        nn.Linear(proj_hidden, proj_dim),
    )


class LeJEPA(nn.Module):
    """Encoder + projector trained by the LeJEPA objective."""

    def __init__(
        self,
        cfg: dict,
        hidden: int = 768,
        proj_dim: int = 64,
        proj_hidden: int = 2048,
    ):
        super().__init__()
        self.backbone = PoolBackbone(cfg)
        mask_token = getattr(self.backbone.encoder, "mask_token", None)
        if mask_token is not None:
            mask_token.requires_grad_(False)
        self.projector = projector_head(hidden, proj_hidden, proj_dim)

    def forward(self, views):
        """Embed and project every view.

        views: the multi-crop output list, the first `n_global` global
        -> ((V, B, hidden) backbone embeddings, (V, B, proj_dim) projected embeddings), in view order
        """
        cls_embeddings = []
        for group in view_groups(views):
            group_batch = concat_views(group)
            if "keep" in group_batch:
                cls = cls_by_subset(self.backbone, group_batch)
            else:
                cls, _ = self.backbone(group_batch)
            cls_embeddings.extend(cls.chunk(len(group)))
        embeddings = torch.stack(cls_embeddings)
        n_views, batch = embeddings.shape[:2]
        projected = self.projector(embeddings.reshape(n_views * batch, -1))
        return embeddings, projected.reshape(n_views, batch, -1)


def view_alignment(projections: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine similarity between the two global views, same-study vs a shuffled-batch control.

    Args:
        projections: (V, B, proj_dim) from `LeJEPA.forward`; the first two views are global.

    Returns:
        (same_study, shuffled) mean cosine similarity scalars.
    """
    view_a, view_b = projections[0], projections[1]
    shuffle = torch.randperm(view_b.shape[0], device=view_b.device)
    same_study = F.cosine_similarity(view_a, view_b, dim=-1).mean()
    shuffled = F.cosine_similarity(view_a, view_b[shuffle], dim=-1).mean()
    return same_study, shuffled


def draw_keep(batch, rates, present=None):
    """(batch, n_sequences) kept mask, each sequence dropped at its rate, at least one kept per row.

    present: (batch, n_sequences) bool, sequences the study has; a missing one is never kept and the
        rescued sequence is drawn among the present ones. None: every study has every sequence.
    """
    n_sequences = len(rates)
    available = torch.ones(batch, n_sequences, dtype=torch.bool, device=rates.device)
    if present is not None:
        available = present.to(rates.device)
    keep = (torch.rand(batch, n_sequences, device=rates.device) >= rates) & available
    none_kept = ~keep.any(dim=1)
    rescued = torch.multinomial(available.float(), 1).squeeze(1)
    keep[none_kept, rescued[none_kept]] = True
    return keep


def knockout_sequences(views, rates, drop_tokens=False, present=None):
    """Knock out sequences per view, always keeping at least one per study.

    views: multi-crop view list, each {"image": (B, C, X, Y, Z)}, sequences as the leading channels
    rates: (n_sequences,) knockout probability per sequence, in channel order
    drop_tokens: attach the kept mask as the view's "keep" for a `SequenceStem`, instead of zeroing
        knocked-out channels to the z-scored mean
    present: (B, n_sequences) bool, sequences each study has, from an `optional_sequences` loader;
        missing ones are always knocked out. None: every study has every sequence
    -> (knocked-out views; per view, (B, n_sequences) kept mask)
    """
    n_sequences = len(rates)
    batch = views[0]["image"].shape[0]
    knocked = []
    keeps = []
    for view in views:
        image = view["image"]
        keep = draw_keep(batch, rates, present)
        if drop_tokens:
            knocked.append({"image": image, "keep": keep})
        else:
            mask = torch.ones(image.shape[:2], device=image.device, dtype=image.dtype)
            mask[:, :n_sequences] = keep.to(image.dtype)
            knocked.append({"image": image * mask[:, :, None, None, None]})
        keeps.append(keep)
    return knocked, keeps


def cls_by_subset(backbone, batch):
    """CLS embedding of each study from only its kept sequences' tokens, one backbone call per kept subset.

    backbone: PoolBackbone over a `SequenceStem` encoder
    batch: {"image": (B, C, X, Y, Z), "keep": (B, n_sequences) bool}
    -> (B, hidden) CLS embeddings
    """
    keep = batch["keep"]
    subsets, subset_of_study = torch.unique(keep.long(), dim=0, return_inverse=True)
    cls = None
    for index, subset in enumerate(subsets.bool()):
        studies = (subset_of_study == index).nonzero(as_tuple=True)[0]
        subset_cls, _ = backbone({"image": batch["image"][studies], "keep": subset})
        if cls is None:
            cls = subset_cls.new_empty(keep.shape[0], subset_cls.shape[-1])
        cls[studies] = subset_cls
    return cls


@torch.no_grad()
def subset_error_sums(embeddings, keeps, n_global):
    """Per kept subset, the summed study-centred, spread-scaled distance of local views to their
    study's global-view centre, and the number of views, over all ranks.

    embeddings: (V, B, hidden) backbone embeddings, global views first
    keeps: per view, (B, n_sequences) kept mask from `knockout_sequences`
    n_global: number of leading global views
    -> ((2**n_sequences,) error sums, (2**n_sequences,) view counts), indexed by subset id sum_m kept_m * 2**m
    """
    centres = embeddings[:n_global].mean(0)
    errors = (embeddings[n_global:] - centres).square().sum(-1)
    n_local = errors.shape[0]
    other_views_mean = (errors.sum(0) - errors) / (n_local - 1)
    centred_errors = errors - other_views_mean + errors.mean()
    spread = (centres - centres.mean(0)).square().sum(-1).mean()
    scaled_errors = centred_errors / spread

    kept = torch.stack(keeps[n_global:])
    n_sequences = kept.shape[-1]
    bit_values = 2 ** torch.arange(n_sequences, device=kept.device)
    subset_ids = (kept.long() * bit_values).sum(-1).flatten()
    n_subsets = 2**n_sequences
    sums = torch.bincount(subset_ids, weights=scaled_errors.flatten(), minlength=n_subsets)
    counts = torch.bincount(subset_ids, minlength=n_subsets).to(sums.dtype)
    return _all_reduce_sum(sums), _all_reduce_sum(counts)


def scores_from_subset_errors(error_sums, counts):
    """v(S) = 1 - mean scaled error of the views keeping S, as `sequence_shapley` input.

    error_sums/counts: (2**n_sequences,) running totals from `subset_error_sums`
    -> {frozenset of kept channel indices: v(S)}, empty subset fixed at 0
    """
    n_sequences = len(counts).bit_length() - 1
    mean_errors = error_sums / counts
    scores = {frozenset(): 0.0}
    for subset_id in range(1, len(counts)):
        subset = frozenset(m for m in range(n_sequences) if subset_id >> m & 1)
        scores[subset] = 1 - mean_errors[subset_id].item()
    return scores


@torch.no_grad()
def subset_scores(backbone, loader, n_sequences, device, value="r2", drop_tokens=False):
    """v(S) of backbone CLS embeddings h_S vs h_full, for every non-empty subset.

    backbone: PoolBackbone returning (cls, patches)
    loader: held-out full preset volumes, {"image": (B, C, X, Y, Z)}
    n_sequences: leading channels that are sequences; later channels are always kept
    value: "r2" for 1 - MSE(h_S, h_full) / Var(h_full), "cosine" for mean cos(h_S - μ, h_full - μ), μ = mean h_full
    drop_tokens: drop S's missing sequences' tokens (`SequenceStem`) instead of zeroing their channels
    -> {frozenset of kept channel indices: v(S)}, empty subset fixed at 0
    """
    subsets = []
    for size in range(1, n_sequences + 1):
        subsets += [frozenset(s) for s in combinations(range(n_sequences), size)]
    embeddings = {subset: [] for subset in subsets}
    for batch in loader:
        image = batch["image"].to(device)
        for subset in subsets:
            mask = torch.ones(image.shape[1], device=device, dtype=image.dtype)
            mask[:n_sequences] = 0
            mask[list(subset)] = 1
            if drop_tokens:
                view = {"image": image, "keep": mask[:n_sequences].bool()}
            else:
                view = {"image": image * mask[None, :, None, None, None]}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, _ = backbone(view)
            embeddings[subset].append(cls.float())

    full = torch.cat(embeddings[frozenset(range(n_sequences))])
    centre = full.mean(dim=0)
    variance = (full - centre).square().sum(dim=1).mean()
    scores = {frozenset(): 0.0}
    for subset in subsets:
        subset_embedding = torch.cat(embeddings[subset])
        if value == "cosine":
            similarity = F.cosine_similarity(subset_embedding - centre, full - centre, dim=1)
            scores[subset] = similarity.mean().item()
        else:
            error = (subset_embedding - full).square().sum(dim=1).mean()
            scores[subset] = (1 - error / variance).item()
    return scores


def sequence_shapley(scores, n_sequences):
    """Exact Shapley value of each sequence from every subset's score.

    scores: {frozenset of channel indices: v(S)}, every subset including the empty one
    n_sequences: number of players
    -> (n_sequences,) Shapley values, in channel order
    """
    values = []
    for player in range(n_sequences):
        others = [i for i in range(n_sequences) if i != player]
        value = 0.0
        for size in range(n_sequences):
            weight = factorial(size) * factorial(n_sequences - size - 1) / factorial(n_sequences)
            for coalition in combinations(others, size):
                without = frozenset(coalition)
                value += weight * (scores[without | {player}] - scores[without])
        values.append(value)
    return torch.tensor(values)


def shapko_rates(shapley, base_rate, delta, rate_min, rate_max, conserve=False):
    """Drop-strong-more update: a knockout rate per sequence from its Shapley value.

    Source: ShapKO, arXiv:2607.09884, Eq. 3.
    shapley: (n_sequences,) Shapley values
    base_rate: rate at uniform importance
    delta: sensitivity, 0 keeps every sequence at `base_rate`
    rate_min/rate_max: clip bounds
    conserve: rescale after clipping so the mean rate equals `base_rate`; can land just outside the bounds
    -> (n_sequences,) knockout rates
    """
    shifted = shapley - shapley.min()
    weights = shifted / shifted.sum()
    uniform = 1 / len(shapley)
    rates = base_rate * (weights / uniform) ** delta
    clipped = rates.clamp(rate_min, rate_max)
    if conserve:
        return clipped * base_rate / clipped.mean()
    return clipped


def power_rates(shapley, base_rate, gamma, floor_mix):
    """Drop-strong-more rate per sequence from its Shapley share, mean exactly `base_rate`, no clipping.

    Source: adapted from ShapKO, arXiv:2607.09884, Eq. 3, without the min-shift.
    shapley: (n_sequences,) Shapley values, negatives treated as 0
    base_rate: mean rate across sequences
    gamma: skew, 0 keeps every sequence at `base_rate`, 1 is proportional to Shapley share
    floor_mix: share of the uniform rate mixed in, so the lowest rate is floor_mix * base_rate
    -> (n_sequences,) knockout rates, each in [floor_mix * base_rate, base_rate * (floor_mix + (1 - floor_mix) * n_sequences)]
    """
    powered = shapley.clamp(min=0) ** gamma
    relative = powered / powered.mean()
    return base_rate * (floor_mix + (1 - floor_mix) * relative)


def subset_gains(scores, n_sequences):
    """What combining sequences adds over one alone, and what one missing sequence costs.

    scores: {frozenset of kept channel indices: v(S)}, every subset
    -> (synergy: v(full) - mean single-sequence v, leave-one-out cost: mean over sequences of v(full) - v(full without it))
    """
    full_set = frozenset(range(n_sequences))
    full = scores[full_set]
    single_total = 0.0
    leave_one_out_total = 0.0
    for m in range(n_sequences):
        single_total += scores[frozenset([m])]
        leave_one_out_total += full - scores[full_set - {m}]
    return full - single_total / n_sequences, leave_one_out_total / n_sequences


def shapley_skew(shapley, synergy, skew_map):
    """Each sequence's Shapley value minus the mean over sequences, normalized; positive = the embedding relies on it more.

    shapley: (n_sequences,) Shapley values
    synergy: from `subset_gains`
    skew_map: "zscore" divides by the std over sequences, "synergy" by `synergy`, so the shared 1/n part of every
        Shapley value cancels and the skew does not flatten as training converges
    -> (n_sequences,) skew, mean 0
    """
    deviation = shapley - shapley.mean()
    if skew_map == "zscore":
        scale = deviation.square().mean().sqrt()
    else:
        scale = torch.tensor(synergy, device=shapley.device)
    return deviation / scale.clamp(min=1e-8)


def lejepa_loss(projections: torch.Tensor, sigreg: SIGReg, n_global: int, lambd: float):
    """Prediction + SIGReg, the whole LeJEPA objective.
    Args:
        projections: (V, B, proj_dim) from `LeJEPA.forward`.
        sigreg: The regularizer, applied to each view separately.
        n_global: How many leading views are global.
        lambd: Trade-off in [0, 1]; 0.05 is the paper's recommended default.

    Returns:
        Tuple of (total, prediction, regularization) scalars.
    """
    centres = projections[:n_global].mean(0)  # (B, proj_dim)
    prediction = (centres.unsqueeze(0) - projections).square().mean()
    regularization = torch.stack([sigreg(view) for view in projections]).mean()
    total = (1 - lambd) * prediction + lambd * regularization
    return total, prediction, regularization


def build_lejepa_transform(cfg):
    """Multi-crop transform of a LeJEPA run, see `mpmri.pretraining.dino.build_transform`."""
    return build_transform(cfg)
