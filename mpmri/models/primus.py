from nnunetv2.utilities.load_weights_utils import interpolate_patch_embed_3d
from timm.layers import RotaryEmbeddingCat
from torch import nn
from torch.utils.checkpoint import checkpoint

class PrimusEncoder(nn.Module):
    """Primus's patch embed and Eva blocks, unpacked so their names match our ViT param groups.

    Source: MIC-DKFZ/dynamic-network-architectures 0.4.4, `Primus.forward` (architectures/primus.py)
    and `Eva.forward_features` (building_blocks/eva.py), without register tokens or patch drop.

    primus: a `Primus` (e.g. `PrimusB`), with any pretrained weights already loaded
    gradient_checkpointing: recompute each block in the backward pass while training
    """

    CLS_LABEL = "gap"

    def __init__(self, primus, gradient_checkpointing):
        super().__init__()
        self.stem = primus.down_projection
        self.position_embeddings = primus.eva.pos_embed
        self.rope = primus.eva.rope
        self.blocks = primus.eva.blocks
        self.norm = primus.eva.norm
        self.grid = tuple(primus.eva.rope.ref_feat_shape)
        self.gradient_checkpointing = gradient_checkpointing
        self.rope_cache = {}

    def position_encodings(self, grid, device):
        """Absolute position embedding and RoPE for `grid`, rescaled from `self.grid` when it differs.

        grid: (gx, gy, gz) token grid of the current input
        -> ((1, N, hidden) position embeddings, (N, 2 * rope dim) RoPE sin/cos)
        """
        if grid == self.grid:
            return self.position_embeddings, self.rope.get_embed()
        position_embeddings = interpolate_patch_embed_3d(
            self.position_embeddings, dict(zip("xyz", self.grid)), dict(zip("xyz", grid))
        )
        if grid not in self.rope_cache:
            rope = RotaryEmbeddingCat(self.rope.dim, in_pixels=False, feat_shape=grid, ref_feat_shape=self.grid)
            self.rope_cache[grid] = rope.get_embed().to(device)
        return position_embeddings, self.rope_cache[grid]

    def encode_tokens(self, image):
        """Patch embed and Eva blocks over one image batch.

        image: (B, C, X, Y, Z), C the stem's input channels
        -> normed final tokens (B, N, hidden)
        """
        embedded = self.stem(image)
        grid = tuple(embedded.shape[2:])
        position_embeddings, rope = self.position_encodings(grid, image.device)
        tokens = embedded.flatten(2).transpose(1, 2) + position_embeddings
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = checkpoint(block, tokens, rope=rope, use_reentrant=False)
            else:
                tokens = block(tokens, rope=rope)
        return self.norm(tokens)

    def forward(self, batch, mask=None):
        """Stacked sequences through one stem; `mask` is accepted for the `PoolBackbone` interface and unused.

        batch: {"image": (B, C, X, Y, Z)}
        -> (mean token (B, hidden), tokens (B, N, hidden))
        """
        tokens = self.encode_tokens(batch["image"])
        return tokens.mean(1), tokens
