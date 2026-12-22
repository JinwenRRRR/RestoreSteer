from __future__ import annotations

import torch


def _rgb_to_ycbcr(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rgb_01 = ((rgb.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    red, green, blue = rgb_01.split(1, dim=1)
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    cb = -0.168736 * red - 0.331264 * green + 0.5 * blue
    cr = 0.5 * red - 0.418688 * green - 0.081312 * blue
    return (luma, torch.cat((cb, cr), dim=1))
