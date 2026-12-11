from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from monai.transforms import Compose
from omegaconf import OmegaConf

PATH_COL = {"t2": "t2_image_path", "adc": "adc_image_path", "dwi": "dwi_image_path"}
SEG_PATH_COLS = ["gland_seg_path", "lesion_seg_path", "sextant_seg_path"]


def resolve_image_paths(df: pd.DataFrame, root: str | Path | None) -> pd.DataFrame:
    """Join `root` onto the sequence and seg path columns, so cohort tables can hold relative paths.

    The split tables written by mpmri/notebooks/make_testsets.ipynb store paths relative to the
    NIfTI root. The datasets below hand whatever the column holds straight to the loader, so the
    join has to happen once, right after the table is read.

    df: cohort table
    root: folder the path columns are relative to; falsy leaves the table untouched
    -> a copy with every present path column made absolute, missing entries left as they are
    """
    if not root:
        return df

    root = Path(root)
    resolved = df.copy()
    for column in [*PATH_COL.values(), *SEG_PATH_COLS]:
        if column in resolved.columns:
            resolved[column] = resolved[column].map(
                lambda path: str(root / path) if pd.notna(path) else path
            )
    return resolved


def patient_subset(cohort, fraction, seed):
    """Studies of the first `fraction` of patients in a seeded shuffle, so smaller fractions nest in larger ones.

    cohort: cohort table with a `MrnID` column
    fraction: share of patients kept, in (0, 1]
    seed: shuffle seed, fixed across fractions so the subsets nest
    -> the kept patients' rows, index reset
    """
    patients = np.sort(cohort["MrnID"].unique())
    shuffled = np.random.default_rng(seed).permutation(patients)
    n_kept = int(np.ceil(len(shuffled) * fraction))
    kept = cohort["MrnID"].isin(shuffled[:n_kept])
    return cohort[kept].reset_index(drop=True)


def load_split(data_config: dict, split: str) -> pd.DataFrame:
    """Read one split's cohort table through the shared data config.

    data_config: resolved data config dict (`root`, `image_root`, `train`/`val`/`test`); an optional
        `train_fraction` keeps that share of the train split's patients (`patient_subset`, seed 0)
    split: which table to read -- "train", "val" or "test"
    -> the cohort table, path columns joined onto `image_root`
    """
    cfg = data_config
    csv_path = Path(cfg["root"]) / cfg[split]
    cohort = resolve_image_paths(pd.read_csv(csv_path), cfg["image_root"])
    fraction = cfg.get("train_fraction", 1.0)
    if split != "train" or fraction == 1.0:
        return cohort
    return patient_subset(cohort, fraction, seed=0)


def describe_split(data_config: dict, split: str, df: pd.DataFrame) -> str:
    """Summarise the table a run is about to train on, for stdout and the tensorboard Text tab.

    data_config: resolved data config dict, for the paths it declares
    split: which table was loaded -- "train", "val" or "test"
    df: the loaded table, for the row and patient counts
    -> markdown summary: source csv, image root, study count, val split presence
    """
    cfg = data_config

    lines = [
        f"- **split**: {split}",
        f"- **csv**: {Path(cfg['root']) / cfg[split]}",
        f"- **image_root**: {cfg['image_root'] or '(table holds absolute paths)'}",
        f"- **studies**: {len(df)}",
    ]

    if cfg.get("val"):
        val_csv = Path(cfg["root"]) / cfg["val"]
        exists = "" if val_csv.exists() else ", MISSING on disk"
        lines.append(f"- **val**: {val_csv} (declared, not used by this trainer{exists})")
    else:
        lines.append("- **val**: none declared")

    return "\n".join(lines)


def build_augment(spec):
    """Ordered list of {"_target_": "<fully-qualified transform class>", **kwargs} -> `Compose`,
    via Hydra's `instantiate` (works for any Python class, not just MONAI's).

    spec: a live config node (e.g. `cfg["preset"]["transforms"]`) or a plain list -- resolved to a
        plain container up front, while still attached to its config root, so any `${other.key}`
        interpolation inside a step (e.g. `pixdim: ${preset.spacing}`) still has something to
        resolve against; a step extracted and re-wrapped on its own no longer does.
    """
    spec = OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else spec
    return Compose([instantiate(OmegaConf.create(step)) for step in spec])


def merge_transform_specs(base, overrides):
    """Apply per-`_target_` keyword overrides onto a base transform spec list, preserving order.

    base: ordered list of {"_target_": ..., **kwargs} -- a live config node (e.g.
        `cfg["preset"]["transforms"]`) or a plain list, the shared pipeline.
    overrides: {"_target_": ..., **kwargs} entries; kwargs merge onto the base entry sharing that
        `_target_` (first match). A `_target_` absent from `base` is appended as a new step.
    -> new plain-dict ordered list; `base`/`overrides` are left untouched.
    """
    if OmegaConf.is_config(base):
        base = OmegaConf.to_container(base, resolve=True)
    merged = [dict(step) for step in base]
    by_target = {step["_target_"]: step for step in merged}
    for override in overrides:
        target = override["_target_"]
        if target in by_target:
            by_target[target].update(override)
        else:
            step = dict(override)
            merged.append(step)
            by_target[target] = step
    return merged
