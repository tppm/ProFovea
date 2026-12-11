import re
from collections import defaultdict

STEM_TOKEN_LEAVES = ("cls", "register_tokens", "mask_token", "position_embeddings")


def get_vit_lr_decay_rate(name, lr_decay_rate, num_layers):
    """Layer-wise lr decay rate for one parameter -- the stem decays most, the heads not at all.

    Source: DINOv2's `get_vit_lr_decay_rate` (dinov2/utils/param_groups.py)
    """
    layer_id = num_layers + 1
    block = re.search(r"backbone\.[^.]*\.?(?:blocks|stages|downsample_layers)\.(\d+)\.", name)
    if block is not None:
        layer_id = int(block.group(1)) + 1
    elif "stem." in name or name.rsplit(".", 1)[-1] in STEM_TOKEN_LEAVES:
        layer_id = 0
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def get_params_groups_with_decay(named_parameters, num_layers, lr_decay_rate, patch_embed_lr_mult):
    """AdamW param groups carrying a layer-wise lr multiplier, fused by hyperparameter set."""
    fused = defaultdict(list)
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        lr_multiplier = get_vit_lr_decay_rate(name, lr_decay_rate, num_layers)
        if "stem." in name:
            lr_multiplier = lr_multiplier * patch_embed_lr_mult
        wd_multiplier = 0.0 if parameter.ndim <= 1 else 1.0
        fused[(lr_multiplier, wd_multiplier, "last_layer" in name)].append(parameter)

    return [
        {"params": params, "lr_multiplier": lr, "wd_multiplier": wd, "is_last_layer": last}
        for (lr, wd, last), params in fused.items()
    ]


def decay_lr_param_groups(
    named_parameters, encoder_prefix, base_lr, weight_decay, lr_decay_rate, num_layers, patch_embed_lr_mult
):
    """AdamW param groups with per-block lr decay for a model wrapping an encoder at `encoder_prefix`."""
    renamed = []
    for name, parameter in named_parameters:
        if name.startswith(encoder_prefix):
            name = "backbone.encoder." + name.removeprefix(encoder_prefix)
        renamed.append((name, parameter))
    groups = get_params_groups_with_decay(renamed, num_layers, lr_decay_rate, patch_embed_lr_mult)
    return [
        {
            "params": group["params"],
            "lr": base_lr * group["lr_multiplier"],
            "weight_decay": weight_decay * group["wd_multiplier"],
        }
        for group in groups
    ]


def decay_undecay_split(named_parameters, extra_undecayed_names=()):
    """Split trainable parameters into a weight-decayed group (matrices) and an undecayed one
    (biases/norms/other 1-D params, plus any leaf name in `extra_undecayed_names`)."""
    decayed, undecayed = [], []
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if parameter.ndim <= 1 or leaf in extra_undecayed_names:
            undecayed.append(parameter)
        else:
            decayed.append(parameter)
    return decayed, undecayed
