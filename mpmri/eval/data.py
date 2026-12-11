from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mpmri.data import ProstateMPPreset
from mpmri.data.common import build_augment

REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSFORM_DIR = REPO_ROOT / "mpmri" / "conf" / "transforms"
SEG_TRANSFORMS = {
    True: TRANSFORM_DIR / "seg_binarize_crop_around_label.yaml",
    False: TRANSFORM_DIR / "seg_select_crop_around_label.yaml",
}

EXTERNAL_PATHWAYS = ("profound", "nnfoundation")


def seg_transform_steps(preset_cfg, binarize=True):
    """Seg-target transform steps cropped/padded to `preset.size` around the mask's centroid, `${preset.*}` resolved against `preset_cfg`.

    binarize: True collapses every non-zero voxel to 1, False keeps `preset.seg.label` alone
    -> plain list of {"_target_": ..., **kwargs} steps
    """
    steps = OmegaConf.load(SEG_TRANSFORMS[binarize])
    root = OmegaConf.create({"preset": {**preset_cfg, "transforms": steps}})
    return OmegaConf.to_container(root.preset.transforms, resolve=True)


def seg_config(cfg, seg_dir, seg_naming, seg_label, binarize=True, seg_column=None):
    """`cfg` rewired to load segmentation masks alongside the image, cropped around the mask's centroid.

    binarize: True collapses every non-zero voxel to 1, False keeps `seg_label` alone
    seg_column: cohort-table column holding each study's mask path, instead of `seg_dir`/`seg_naming`
    -> a copy with the matching transforms and no cache
    """
    if cfg["pathway"] not in ("preset", "nnfoundation"):
        raise SystemExit(
            f"segmentation eval needs one token grid to decode; pathway {cfg['pathway']!r} has none"
        )
    seg = {"dir": seg_dir, "naming": seg_naming, "label": seg_label, "binarize": binarize}
    if seg_column:
        seg["column"] = seg_column
    preset = {**cfg["preset"], "cache_dir": None, "seg": seg}
    preset["transforms"] = seg_transform_steps(preset, binarize)
    return {**cfg, "preset": preset}


class LabeledProstate(Dataset):
    """Wrap a base prostate dataset so each item also carries its scalar classification label.

    Item: the base item dict, plus {"label": float32}.
    """

    def __init__(self, base, label_col):
        self.base = base
        self.labels = base.df[label_col].to_numpy(dtype="float32")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        item["label"] = self.labels[index]
        return item


class _AugmentedImages(Dataset):
    """Wrap a dataset yielding `{"image": tensor, ...}` so `augment` runs on just the image tensor."""

    def __init__(self, base, augment):
        self.base = base
        self.augment = augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        item["image"] = self.augment(item["image"])
        return item


def build_eval_loader(cfg, df, label_col, batch_size, num_workers=8):
    """Deterministic (unshuffled) loader that yields model inputs plus a `label` tensor.

    df: cohort table; rows with no value in `label_col` are dropped
    """
    has_label = df[label_col].notna()
    if not has_label.any():
        raise SystemExit(f"none of the {len(df)} studies has a value in label column {label_col!r}")
    if not has_label.all():
        print(f"[build_eval_loader] dropping {int((~has_label).sum())}/{len(df)} studies with no {label_col!r}")
        df = df[has_label].reset_index(drop=True)
    loading = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2 if num_workers else None,
    )
    if cfg["pathway"] in ("preset", *EXTERNAL_PATHWAYS):
        cfg = {**cfg, "preset": {**cfg["preset"], "cache_dir": None}}

    dataset = LabeledProstate(ProstateMPPreset(cfg, df), label_col)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, **loading)


def glovita_features(features_root, model, labels_csv, df, label_col):
    """Pooled features written by MIC-DKFZ/image_classification (`glovita_extract_features`), in `df`'s order.

    features_root: one folder per cohort table, named after `labels_csv`'s stem, holding
        `cases.csv` (`mpmri.preprocessing.glovita_cases`) and `features_{model}/{train,val,test}.h5`
    model: "vit", the nnFoundation checkpoint the features came from
    df: cohort table with resolved image paths, already filtered to the task
    label_col: column holding the scalar label; rows without one are dropped
    -> (rows of `df` with features and a label, {"mean"/"gap"/"mean_gap": (N, hidden) float32}, labels (N,) float32)
    """
    cohort_dir = Path(features_root) / Path(labels_csv).stem
    cases = pd.read_csv(cohort_dir / "cases.csv")
    t2_by_case = dict(zip(cases["case_id"], cases["t2_image_path"]))
    feature_by_t2 = {}
    for split_file in sorted((cohort_dir / f"features_{model}").glob("*.h5")):
        with h5py.File(split_file, "r") as h5:
            split_features = h5["features"][:].astype(np.float32)
            split_case_ids = [case_id.decode() for case_id in h5["case_ids"][:]]
        for case_id, feature in zip(split_case_ids, split_features):
            feature_by_t2[t2_by_case[case_id]] = feature
    has_features = df["t2_image_path"].isin(feature_by_t2)
    has_label = df[label_col].notna()
    print(f"glovita features for {int(has_features.sum())}/{len(df)} studies in {cohort_dir}, "
          f"{int((has_features & has_label).sum())} of them with a {label_col!r}")
    if not (has_features & has_label).any():
        raise SystemExit(f"no labelled study has features in {cohort_dir / f'features_{model}'}; "
                         "run mpmri/slurm/glovita_nnfoundation.sh for this cohort and model first")
    dataset_df = df[has_features & has_label].reset_index(drop=True)
    pooled = np.stack([feature_by_t2[t2] for t2 in dataset_df["t2_image_path"]])
    features = {"mean": pooled, "gap": pooled, "mean_gap": np.concatenate([pooled, pooled], axis=1)}
    labels = dataset_df[label_col].to_numpy(dtype="float32")
    return dataset_df, features, labels


def build_labeled_train_loader(
    cfg, df, label_col, batch_size, num_workers=8, aug_spec=None, balance_classes=False
):
    """Shuffled, augmented loader for supervised finetuning, yielding model inputs plus `label`.

    `build_eval_loader` is deterministic and unaugmented, built for one-pass frozen feature
    extraction -- wrong for a training loop that runs many epochs. Fixed-grid pathways only: "preset"
    and the external encoders read through it (`EXTERNAL_PATHWAYS`).

    cfg: loaded config; `pathway` "preset", "profound" or "nnfoundation"
    df: cohort table with resolved image paths
    label_col: column holding the scalar label
    batch_size, num_workers: loader sizing
    aug_spec: transform steps appended after the base preset transforms, or None to skip
    balance_classes: draw with a `WeightedRandomSampler` over inverse label frequency instead of
        shuffling plainly
    -> DataLoader
    """
    if cfg["pathway"] not in ("preset", *EXTERNAL_PATHWAYS):
        raise SystemExit(f"finetuning needs pathway 'preset', 'profound' or 'nnfoundation', got {cfg['pathway']!r}")

    base = ProstateMPPreset(cfg, df)
    dataset = LabeledProstate(base, label_col)
    if aug_spec:
        dataset = _AugmentedImages(dataset, build_augment(aug_spec))

    sampler = None
    if balance_classes:
        class_weight = 1.0 / base.df[label_col].value_counts()
        weights = base.df[label_col].map(class_weight).to_numpy()
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers else None,
    )
