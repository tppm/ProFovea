import torch
import torch.nn as nn


class RotaryPositionEmbedding3D(nn.Module):
    """3D rotary position embedding (RoPE) over physical/token coordinates."""

    def __init__(self, head_dim: int, base: float = 100.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary position embedding.")
        n_freqs = head_dim // 2
        exponents = torch.arange(n_freqs, dtype=torch.float32) / n_freqs
        self.register_buffer("freqs", 1.0 / (base**exponents))  # (n_freqs,)
        self.register_buffer("axis_id", torch.arange(n_freqs) % 3)  # round-robin over x/y/z

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn per-token coordinates into per-token rotation angles.

        Args:
            coords: (B, N, 3) coordinates, one per token, in any consistent unit (e.g. mm).

        Returns:
            (cos, sin), each (B, N, head_dim), ready to broadcast against a (B, heads, N,
            head_dim) query/key tensor via `apply_rotary`.
        """
        axis_coord = coords[..., self.axis_id]  # (B, N, n_freqs); gather this freq's axis
        angles = axis_coord * self.freqs  # (B, N, n_freqs)
        angles = torch.cat([angles, angles], dim=-1)  # (B, N, head_dim); rotate_half convention
        return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate a query/key tensor by (cos, sin) from `RotaryPositionEmbedding3D`.

    Args:
        x: (B, heads, N, head_dim) query or key.
        cos, sin: (B, N, head_dim).

    Returns:
        (B, heads, N, head_dim), rotated.
    """
    cos = cos.unsqueeze(1).to(x.dtype)  # (B, 1, N, head_dim) -> broadcasts over heads
    sin = sin.unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin
