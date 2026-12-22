from __future__ import annotations

import torch
import torch.nn.functional as F


class MidBandDetailObserver:
    """Task-agnostic detail survival score that ignores the finest nuisance band.

    Raw high-frequency energy is unsafe for restoration control because rain,
    noise, ringing and compression artifacts can all look "sharp".  This
    observer locally normalizes luminance and measures only the 3--7 and 7--15
    pixel bands.  Higher is better.  It never proposes pixels and is used only
    as a non-collapse constraint for Hard lookahead and Local realization.
    """

    def __init__(self, analysis_long_side: int = 256) -> None:
        if int(analysis_long_side) < 32:
            raise ValueError("detail analysis long side must be at least 32")
        self.analysis_long_side = int(analysis_long_side)

    @staticmethod
    def _smooth(value: torch.Tensor, kernel: int) -> torch.Tensor:
        return F.avg_pool2d(
            value, kernel_size=kernel, stride=1, padding=kernel // 2, count_include_pad=False
        )

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        value = ((image.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)
        luminance = 0.299 * value[:, 0:1] + 0.587 * value[:, 1:2] + 0.114 * value[:, 2:3]
        height, width = luminance.shape[-2:]
        longest = max(height, width)
        if longest > self.analysis_long_side:
            scale = self.analysis_long_side / float(longest)
            luminance = F.interpolate(
                luminance,
                size=(max(32, round(height * scale)), max(32, round(width * scale))),
                mode="area",
            )
        local_mean = self._smooth(luminance, 15)
        centered = luminance - local_mean
        local_scale = (self._smooth(centered.square(), 15) + 0.0001).sqrt()
        return centered / local_scale

    @staticmethod
    def _trimmed_rms(value: torch.Tensor) -> torch.Tensor:
        magnitude = value.abs().flatten(1)
        low = torch.quantile(magnitude, 0.1, dim=1, keepdim=True)
        high = torch.quantile(magnitude, 0.9, dim=1, keepdim=True)
        keep = ((magnitude >= low) & (magnitude <= high)).to(magnitude)
        energy = (magnitude.square() * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)
        return energy.sqrt().mean()

    @torch.no_grad()
    def evaluate(self, image: torch.Tensor) -> float:
        normalized = self._prepare(image)
        smooth3 = self._smooth(normalized, 3)
        smooth7 = self._smooth(normalized, 7)
        smooth15 = self._smooth(normalized, 15)
        band_3_7 = self._trimmed_rms(smooth3 - smooth7)
        band_7_15 = self._trimmed_rms(smooth7 - smooth15)
        return float((0.65 * band_3_7 + 0.35 * band_7_15).item())
