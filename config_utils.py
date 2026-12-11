from pathlib import Path

from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir


FAMILY_HYDRA_CONFIG = {
    "lejepa": "train_lejepa",
    "supervised": "train_supervised",
    "mae": "train_mae",
    "nnfoundation": "nnfoundation",
}


def load_config(path: str | Path) -> dict:
    """Load a YAML config: Hydra-composed when it has `defaults:`, else read as is.

    path: YAML config file
    -> fully resolved config dict
    """
    path = Path(path)
    cfg = OmegaConf.load(path)
    if "defaults" in cfg:
        return _load_hydra_config(path, cfg)
    return OmegaConf.to_container(cfg, resolve=True)


def _load_hydra_config(path: Path, raw) -> dict:
    """Fully resolve a Hydra-format experiment config via real composition.

    path: mpmri/conf/experiment/<family>/<name>.yaml (any nesting depth under `experiment/`).
    raw: that file's own top-level content, already loaded -- read only for `family`.
    -> resolved config dict
    """

    resolved_path = path.resolve()
    experiment_dir = next(p for p in resolved_path.parents if p.name == "experiment")
    conf_dir = experiment_dir.parent
    override_name = resolved_path.relative_to(experiment_dir).with_suffix("").as_posix()

    config_name = FAMILY_HYDRA_CONFIG[raw["family"]]
    with initialize_config_dir(config_dir=str(conf_dir), version_base=None):
        composed = compose(config_name=config_name, overrides=[f"experiment={override_name}"])
    return OmegaConf.to_container(composed, resolve=True)


def dump_config(cfg: dict) -> str:
    """Render a resolved config dict back to a YAML string, for logging/backtracing a run."""
    return OmegaConf.to_yaml(OmegaConf.create(cfg))
