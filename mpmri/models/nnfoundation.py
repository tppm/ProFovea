from dynamic_network_architectures.architectures.primus import Primus
from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer
from mpmri.models.primus import PrimusEncoder

PRETRAIN_PATCH_SIZE = (192, 192, 192)
VIT_PATCH_SIZE = (8, 8, 8)


def load_nnfoundation_weights(network, checkpoint_path, input_channels, patch_size):
    """Load an nnFoundation checkpoint's stem and encoder into `network` through nnU-Net's own loader.

    network: `Primus`; its learned position embedding, if any, is resized
    input_channels: the network's stem channels; the 1-channel pretrained stem is adapted to them
    patch_size: downstream input size, passed to the loader alongside the 192^3 pretraining size
    """
    PretrainedTrainer.load_pretrained_weights(
        network,
        checkpoint_path,
        pt_input_channels=1,
        downstream_input_channels=input_channels,
        pt_input_patchsize=PRETRAIN_PATCH_SIZE,
        downstream_input_patchsize=tuple(patch_size),
        pt_key_to_encoder=network.key_to_encoder,
        pt_key_to_stem=network.key_to_stem,
        pt_keys_to_in_proj=network.keys_to_in_proj,
        pt_key_to_lpe=getattr(network, "key_to_lpe", None),
    )


class SequenceConcatReadout:
    """Probe readout in nnssl's (Z, Y, X) axis order: every sequence stacked into the stem's channels
    (`stack_sequences`), or each sequence through the 1-channel stem on its own and the per-sequence
    mean tokens concatenated.

    Source: nnU-Net `SimpleITKIO.read_images` (`sitk.GetArrayFromImage`, Z, Y, X) with the checkpoint
    plan's identity `transpose_forward`; stacked channels and token-mean pooling as in
    MIC-DKFZ/image_classification `glovita/models/img_encoder/nnfoundation.py` (`nnFoundationEncoder`).

    batch: {"image": (B, S, X, Y, Z)}
    -> stacked: (mean token "gap" (B, hidden), tokens (B, N, hidden) in (Z, Y, X) flatten order);
        per sequence: (seq_concat (B, S * hidden), per-sequence mean tokens (B, S, hidden))
    """

    CLS_LABEL = "seq_concat"

    def forward(self, batch):
        image_zyx = batch["image"].permute(0, 1, 4, 3, 2)
        if self.stack_sequences:
            return super().forward({"image": image_zyx})
        batch_size, n_sequences = image_zyx.shape[:2]
        volumes = image_zyx.reshape(batch_size * n_sequences, 1, *image_zyx.shape[2:])
        pooled, _ = super().forward({"image": volumes})
        per_study = pooled.reshape(batch_size, n_sequences, -1)
        return per_study.flatten(1), per_study


class NNFoundationViT(SequenceConcatReadout, PrimusEncoder):
    """nnFoundationViT's Primus/Eva encoder, with its pretrained weights.

    cfg: `nnfoundation.stack_sequences` true feeds every sequence as a channel of one stem
        (finetuning), false encodes each sequence through the 1-channel stem (probing, as pretrained);
        `preset.size` fixes the token grid
    checkpoint_path: nnFoundationViT `checkpoint_final.pth`, or None for random init
    """

    def __init__(self, cfg, checkpoint_path=None, device="cpu"):
        nnfoundation = cfg["nnfoundation"]
        in_channels = len(cfg["sequences"]) if nnfoundation["stack_sequences"] else 1
        input_shape = tuple(cfg["preset"]["size"])
        primus = Primus(
            input_channels=in_channels,
            embed_dim=1056,
            patch_embed_size=VIT_PATCH_SIZE,
            num_classes=1,
            eva_depth=40,
            eva_numheads=16,
            input_shape=input_shape,
            init_values=0.1,
            scale_attn_inner=True,
        )
        if checkpoint_path is not None:
            load_nnfoundation_weights(primus, checkpoint_path, in_channels, input_shape)
        super().__init__(primus, nnfoundation["gradient_checkpointing"])
        self.stack_sequences = nnfoundation["stack_sequences"]
        if self.stack_sequences:
            self.CLS_LABEL = "gap"
