import random
import torch
import torch.nn.functional as F

from mpmri.data.common import build_augment, merge_transform_specs


def random_resized_crop(volume: torch.Tensor, out_size, pct) -> torch.Tensor:
    """Crop a random sub-volume (each axis a fraction of that axis's length, drawn from `pct`)
    and resize it to `out_size`.

    Args:
        volume: (C, X, Y, Z) image.
        out_size: (X, Y, Z) size every crop is resized to.
        pct: (min, max) fraction of each axis's length the crop covers.

    Returns:
        (C, *out_size) crop.
    """
    dims = volume.shape[1:]
    frac = random.uniform(*pct)
    crop = [max(1, round(d * frac)) for d in dims]
    start = [random.randint(0, d - c) for d, c in zip(dims, crop)]
    region = volume[
        :,
        start[0] : start[0] + crop[0],
        start[1] : start[1] + crop[1],
        start[2] : start[2] + crop[2],
    ]
    resized = F.interpolate(
        region[None].float(), size=out_size, mode="trilinear", align_corners=False
    )[0]
    return resized


def _resolve_local_size(global_size, spec, patch_size=None):
    """Local view's output size, given the realized global view's own output size.

    global_size: (X, Y, Z) global view output size for one sequence.
    spec: None -> same as global_size (fixed, same token budget as global); a float -> that
        fraction of global_size, patch-quantized if `patch_size` given; a literal (X, Y, Z) ->
        that exact size (e.g. the LeJEPA paper's 96^3 local vs 224^2 global).
    patch_size: (px, py, pz) for this sequence, or None when sizes aren't patch-aligned.
    -> (X, Y, Z) local output size.
    """
    if spec is None:
        return tuple(global_size)
    if isinstance(spec, (int, float)):
        if patch_size is not None:
            return tuple(max(p, (int(d * spec) // p) * p) for d, p in zip(global_size, patch_size))
        return tuple(max(1, round(d * spec)) for d in global_size)
    return tuple(spec)


def build_view_augments(aug_spec):
    """Global-pair + local `Compose`, from a shared base transform-spec list plus per-view
    keyword overrides -- see `mpmri.data.common.merge_transform_specs`.

    aug_spec: {"base": [...], "global": [[...], [...]], "local": [...]}, loaded from a config's
        `aug` key (e.g. `aug: mpmri/conf/aug/strong.yaml`).
    -> (global_augment: [Compose, Compose], local_augment: Compose)
    """
    base = aug_spec["base"]
    global_augment = [build_augment(merge_transform_specs(base, ov)) for ov in aug_spec["global"]]
    local_augment = build_augment(merge_transform_specs(base, aug_spec["local"]))
    return global_augment, local_augment


class MultiCropTransform:
    """Multi-crop for the preset pathway: 2 global (wide) + `n_local` (narrow) views.

    local_size: None resizes local crops to the same grid as global (today's default, constant
        token budget across views); a float resizes them to that fraction of `size`; a literal
        (X, Y, Z) fixes a separate resolution -- e.g. the LeJEPA paper's 96^3 local vs 224^2
        global. See `_resolve_local_size`.
    patch_size: (px, py, pz), so a fractional `local_size` lands on a whole number of tokens
        instead of a grid the stem's strided conv would silently truncate.
    global_augment/local_augment: the [Compose, Compose]/Compose pair from `build_view_augments`,
        built by the caller from the config's `aug` key.
    """

    def __init__(
        self,
        size,
        global_augment,
        local_augment,
        n_local=6,
        global_pct=(0.4, 1.0),
        local_pct=(0.05, 0.4),
        local_size=None,
        patch_size=None,
    ):
        self.size = tuple(size)
        self.local_size = _resolve_local_size(self.size, local_size, patch_size)
        self.n_local = n_local
        self.global_pct = global_pct
        self.local_pct = local_pct
        self.global_augment = global_augment
        self.local_augment = local_augment

    def _view(self, images: torch.Tensor, pct, augment, out_size) -> dict:
        """One view of a whole batch: crop+resize each study independently, then stack."""
        crops = [augment(random_resized_crop(img, out_size, pct)) for img in images]
        return {"image": torch.stack([torch.as_tensor(c) for c in crops])}

    def __call__(self, batch: dict) -> list[dict]:
        """Batch -> list of view batches; the first 2 are global."""
        images = batch["image"]
        views = [
            self._view(images, self.global_pct, augment, self.size)
            for augment in self.global_augment
        ]
        views += [
            self._view(images, self.local_pct, self.local_augment, self.local_size)
            for _ in range(self.n_local)
        ]
        return views

    def views_for_study(self, image: torch.Tensor):
        """Every view of a single study, globals first -- the per-study form of `__call__`.

        `__call__` crops a whole batch at once, which only works in the training loop. This does
        one study, so a `Dataset` can call it and the crops land in the loader's worker processes.

        Args:
            image: (C, X, Y, Z) preset volume for one study.

        Returns:
            List of V (C, *view_size) crops in fp16 -- they sit V-deep in the loader queue, and
            z-normed voxels sit near +-5, far inside fp16 range.
        """
        crops = []
        for augment in self.global_augment:
            crop = random_resized_crop(image, self.size, self.global_pct)
            crops.append(augment(crop))
        for _ in range(self.n_local):
            crop = random_resized_crop(image, self.local_size, self.local_pct)
            crops.append(self.local_augment(crop))
        return [torch.as_tensor(crop).as_subclass(torch.Tensor).half() for crop in crops]

    def set_random_state(self, seed: int):
        """Reseed every augmentation pipeline, one distinct stream each."""
        for offset, augment in enumerate(self.global_augment):
            augment.set_random_state(seed + offset)
        self.local_augment.set_random_state(seed + len(self.global_augment))


def build_transform(cfg: dict):
    """Multi-crop transform of the preset pathway.

    The augmentation comes from the config's `aug` spec, see `build_view_augments`.
    """
    train = cfg["train"]
    preset = cfg["preset"]
    global_augment, local_augment = build_view_augments(cfg["aug"])
    kwargs = {
        "n_local": train["n_local"],
        "global_pct": tuple(preset["global_pct"]),
        "local_pct": tuple(preset["local_pct"]),
    }
    if "local_size" in preset:
        kwargs["local_size"] = preset["local_size"]
    return MultiCropTransform(
        preset["size"], global_augment, local_augment, patch_size=cfg["patch"]["t2"], **kwargs
    )
