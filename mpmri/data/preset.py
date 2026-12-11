import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import pandas as pd
import torch
from monai.data import Dataset as MonaiDataset
from monai.data import PersistentDataset
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from mpmri.data.common import PATH_COL, build_augment
from mpmri.data.segmentation import has_label, seg_path_for, seg_probe_transform

NORMALIZE_TARGET = "monai.transforms.NormalizeIntensityd"


class ProstateMPPreset(Dataset):
    """T2/ADC/DWI resampled onto one grid shared by every sequence and every patient. """

    collate = None

    def __init__(self, cfg: dict, df: pd.DataFrame, optional_sequences=()):
        self.cfg = cfg
        transforms = cfg["preset"]["transforms"]
        steps = OmegaConf.to_container(transforms, resolve=True) if OmegaConf.is_config(transforms) else transforms
        if not cfg["normalize"]:
            steps = [s for s in steps if s["_target_"] != NORMALIZE_TARGET]
        uses_seg = any("keys" in step and "seg" in step["keys"] for step in steps)
        crops_on_label = any("seg_key" in step for step in steps)

        seg_column = cfg["preset"]["seg"].get("column") if uses_seg else None
        required_sequences = [s for s in cfg["sequences"] if s not in optional_sequences]
        required_columns = [PATH_COL[s] for s in required_sequences] + ([seg_column] if seg_column else [])
        self.df = df.dropna(subset=required_columns).reset_index(drop=True)
        present_columns = [f"present_{s}" for s in cfg["sequences"]]
        if optional_sequences:
            present = {f"present_{s}": self.df[PATH_COL[s]].notna() for s in cfg["sequences"]}
            self.df = self.df.assign(**present)
            for sequence in optional_sequences:
                self.df[PATH_COL[sequence]] = self.df[PATH_COL[sequence]].fillna(self.df[PATH_COL["t2"]])

        if uses_seg:
            seg_cfg = cfg["preset"]["seg"]
            label = seg_cfg["label"]
            for step in steps:
                crops_reduced_mask = "seg_key" in step and step["seg_key"] in step["keys"]
                if "label" in step and not crops_reduced_mask:
                    step["label"] = label
            if seg_column:
                seg_paths = self.df[seg_column]
            else:
                seg_dir = Path(seg_cfg["dir"])
                seg_paths = self.df[PATH_COL["t2"]].apply(
                    lambda t2: seg_path_for(t2, seg_dir, seg_cfg["naming"])
                )
            probe = seg_probe_transform(cfg["preset"]["spacing"], seg_cfg["binarize"]) if crops_on_label else None

            keep, absent, unlabelled, multi_volume = [], [], [], []
            sequence_paths = self.df[[PATH_COL[s] for s in cfg["sequences"]]].itertuples(index=False)
            for t2, seg, study_paths in zip(self.df[PATH_COL["t2"]], seg_paths, sequence_paths):
                if not Path(seg).exists():
                    absent.append((t2, seg))
                    keep.append(False)
                elif any(math.prod(nib.load(path).shape[3:]) > 1 for path in study_paths):
                    multi_volume.append((t2, seg))
                    keep.append(False)
                elif crops_on_label and not has_label(t2, seg, label, probe):
                    unlabelled.append((t2, seg))
                    keep.append(False)
                else:
                    keep.append(True)

            dropped = len(keep) - sum(keep)
            if dropped:
                print(f"[ProstateMPPreset] dropping {dropped}/{len(keep)} studies")
                for reason, examples in (
                    ("no segmentation file at the derived path", absent),
                    (f"file exists but holds no label-{label} voxel", unlabelled),
                    ("a 4D (multi-volume) sequence file", multi_volume),
                ):
                    if not examples:
                        continue
                    print(f"  {len(examples)} with {reason}, e.g.:")
                    for t2, seg in examples[:5]:
                        print(f"    t2:  {t2}")
                        print(f"    seg: {seg}")
            self.df = self.df[keep].reset_index(drop=True)
            seg_paths = seg_paths[keep].reset_index(drop=True)

        self.present = None
        if optional_sequences:
            self.present = torch.tensor(self.df[present_columns].to_numpy(dtype=bool))
            missing_counts = {s: int((~self.df[f"present_{s}"]).sum()) for s in cfg["sequences"]}
            print(f"[ProstateMPPreset] {len(self.df)} studies, missing per sequence: {missing_counts}")

        records = [{s: row[PATH_COL[s]] for s in cfg["sequences"]} for _, row in self.df.iterrows()]
        if uses_seg:
            for record, seg_path in zip(records, seg_paths):
                record["seg"] = str(seg_path)
        transform = build_augment(steps)

        cache_dir = cfg["preset"]["cache_dir"]
        if cache_dir:
            spacing = "x".join(str(v) for v in cfg["preset"]["spacing"])
            size = "x".join(str(v) for v in cfg["preset"]["size"])
            norm = "norm" if cfg["normalize"] else "raw"
            name = f"{'-'.join(cfg['sequences'])}_sp{spacing}_sz{size}_{norm}"
            if uses_seg:
                name += f"_seg{cfg['preset']['seg']['label']}"
            if uses_seg and cfg["preset"]["seg"].get("channel", False):
                name += "_segchannel"
            if "seg" in steps[-1]["keys"]:
                steps_hash = hashlib.sha1(json.dumps(steps, sort_keys=True).encode()).hexdigest()[:10]
                name += f"_withmask_{steps_hash}"
            self.data = PersistentDataset(records, transform, cache_dir=Path(cache_dir) / name)
        else:
            self.data = MonaiDataset(records, transform)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict:
        transformed = self.data[index]
        item = {"image": torch.as_tensor(transformed["image"]).float()}  # (3, X, Y, Z)
        if "seg" in transformed:
            item["seg"] = torch.as_tensor(transformed["seg"]).float()  # (1, X, Y, Z)
        if self.present is not None:
            present = self.present[index]
            channel_mask = present.to(item["image"].dtype)[:, None, None, None]
            item["image"][: len(present)] *= channel_mask
            item["present"] = present
        return item


class MultiCropStudies(Dataset):
    """Wrap a study dataset so each item is already that study's augmented multi-crop views.

    - Item: {"views": V (C, X, Y, Z) crops} -> default collate gives V (B, C, X, Y, Z) batches, plus
      the base item's "present" when it has one.
    """

    def __init__(self, base: Dataset, transform):
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        study = self.base[index]
        item = {"views": self.transform.views_for_study(study["image"])}
        if "present" in study:
            item["present"] = study["present"]
        return item
