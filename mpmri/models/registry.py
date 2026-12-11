import copy
import torch
from torch.utils.flop_counter import FlopCounterMode
from mpmri.models.model import ChannelStackStem, Encoder, FoveatedStem, SequenceStem

def build_channel_stack_encoder(cfg, in_channels):
    train, model_cfg = cfg["train"], cfg["model"]
    preset = cfg["preset"]
    patch_size = cfg["patch"]["t2"]
    foveation = model_cfg.get("foveation")
    if foveation:
        in_plane_mm = preset["spacing"][0]
        stem = FoveatedStem(
            in_channels=in_channels,
            hidden=train["hidden"],
            view_size=preset["size"],
            patch_sizes=[round(mm / in_plane_mm) for mm in foveation["patch_mm"]],
            patch_d=patch_size[2],
            radii=[mm / in_plane_mm for mm in foveation.get("radii_mm", [])],
            metric=foveation["metric"],
            uniform_patch=patch_size[0],
            normalize_coords=model_cfg.get("rope_normalize", False),
            per_sequence=model_cfg.get("stem") == "per_sequence",
            splits=foveation.get("splits"),
            margin_mm=foveation.get("margin_mm", 0),
            spacing=preset["spacing"],
        )
    else:
        stem_class = SequenceStem if model_cfg.get("stem") == "per_sequence" else ChannelStackStem
        stem = stem_class(
            in_channels=in_channels,
            patch_size=patch_size,
            hidden=train["hidden"],
            normalize_coords=model_cfg.get("rope_normalize", False),
        )
    return Encoder(
        stem,
        hidden=train["hidden"],
        heads=train["heads"],
        mlp_dim=train["mlp_dim"],
        layers=train["layers"],
        gradient_checkpointing=model_cfg["gradient_checkpointing"],
        num_register_tokens=model_cfg["num_register_tokens"],
        token_drop_pct=model_cfg.get("token_drop_pct", 0.0),
        missing_token=model_cfg.get("missing_token", False),
    )


def preset_in_channels(cfg):
    """Input channels of the preset pathway: one per sequence, plus the gland mask when `preset.seg.channel` is set."""
    seg_channel = 1 if cfg["preset"].get("seg", {}).get("channel", False) else 0
    return len(cfg["sequences"]) + seg_channel


def encoder_cost(encoder, cfg):
    """Parameter count and forward GFLOPs of a preset encoder on one `preset.size` view, counted on a meta-device copy.

    encoder: the backbone downstream tasks use
    cfg: composed config; reads `preset.size`, `sequences`, `preset.seg.channel`
    -> {"encoder_gflops", "encoder_params_m"}; empty for a mask foveation without fixed `splits`,
        whose token count differs per study
    """
    foveation = cfg["model"].get("foveation") or {}
    if foveation.get("metric") == "mask" and foveation.get("splits") is None:
        return {}
    view = {"image": torch.zeros(1, preset_in_channels(cfg), *cfg["preset"]["size"], device="meta")}
    meta_encoder = copy.deepcopy(encoder).to("meta").eval()
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        meta_encoder(view)
    n_parameters = sum(parameter.numel() for parameter in encoder.parameters())
    return {"encoder_gflops": counter.get_total_flops() / 1e9, "encoder_params_m": n_parameters / 1e6}


def build_preset_encoder(cfg):
    return build_channel_stack_encoder(cfg, preset_in_channels(cfg))


def build_profound_encoder(cfg):
    from mpmri.models.profound import ProFoundEncoder

    return ProFoundEncoder(cfg, checkpoint_path=None)


BACKBONES = {
    "preset": build_preset_encoder,
    "profound": build_profound_encoder,
}
