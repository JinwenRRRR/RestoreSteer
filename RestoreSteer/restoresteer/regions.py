"""Regional structure scores used in geometry optimization and acceptance."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .boundaries import StructureBoundaryEnergy, _reflect_average
from .scores import CompatibilityResult


class RegionBalancedStructureEnergy(StructureBoundaryEnergy):
    """Structure energy that prevents large flat regions hiding local errors."""

    name = "region_balanced_degradation_invariant_structure"

    def __init__(
        self,
        *args,
        common_blur_kernel: int = 7,
        region_rows: int = 9,
        region_columns: int = 16,
        hard_region_fraction: float = 0.2,
        hard_region_weight: float = 1.0,
        border_region_weight: float = 0.0,
        border_side_temperature: float = 0.05,
        reliability_floor: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if common_blur_kernel <= 0 or common_blur_kernel % 2 == 0:
            raise ValueError("common blur kernel must be a positive odd integer")
        if region_rows <= 0 or region_columns <= 0:
            raise ValueError("region grid dimensions must be positive")
        if (
            not 0 < hard_region_fraction <= 1
            or hard_region_weight < 0
            or border_region_weight < 0
            or (border_side_temperature <= 0)
        ):
            raise ValueError("invalid hard-region settings")
        if not 0 <= reliability_floor <= 1:
            raise ValueError("reliability floor must lie in [0,1]")
        self.common_blur_kernel = int(common_blur_kernel)
        self.region_rows = int(region_rows)
        self.region_columns = int(region_columns)
        self.hard_region_fraction = float(hard_region_fraction)
        self.hard_region_weight = float(hard_region_weight)
        self.border_region_weight = float(border_region_weight)
        self.border_side_temperature = float(border_side_temperature)
        self.reliability_floor = float(reliability_floor)

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        return None

    def _normalized_structure(self, value_neg1, analysis_size):
        common = _reflect_average(value_neg1.float(), self.common_blur_kernel)
        return super()._normalized_structure(common, analysis_size)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        (
            obs_coordinate,
            cand_coordinate,
            obs_magnitude,
            cand_magnitude,
            obs_direction,
            cand_direction,
            reliability,
        ) = self._fields(candidate)
        coordinate = torch.sqrt((cand_coordinate - obs_coordinate).square() + 1e-06).mean(
            dim=1, keepdim=True
        )
        gradient = torch.sqrt((cand_magnitude - obs_magnitude).square() + 1e-06)
        orientation = 0.5 * (1.0 - (cand_direction * obs_direction).sum(dim=1, keepdim=True))
        orientation_support = (0.5 * (obs_magnitude + cand_magnitude)).detach()
        orientation = orientation * orientation_support
        normalized_reliability = (
            reliability / reliability.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-06)
        ).clamp(0.0, 1.0)
        reliability = (
            self.reliability_floor + (1.0 - self.reliability_floor) * normalized_reliability
        )
        nuisance_terms = {}
        per_pixel = reliability * (
            self.coordinate_weight * coordinate
            + self.gradient_weight * gradient
            + self.orientation_weight * orientation
        )
        rows = min(self.region_rows, per_pixel.shape[-2])
        columns = min(self.region_columns, per_pixel.shape[-1])
        region_errors = F.adaptive_avg_pool2d(per_pixel, (rows, columns))
        flat_regions = region_errors.flatten(1)
        hard_count = max(1, round(flat_regions.shape[1] * self.hard_region_fraction))
        hard_values, hard_indices = flat_regions.topk(hard_count, dim=1)
        balanced_score = flat_regions.mean()
        hard_score = hard_values.mean()
        border_mask = torch.zeros_like(region_errors)
        border_mask[..., 0, :] = 1.0
        border_mask[..., -1, :] = 1.0
        border_mask[..., :, 0] = 1.0
        border_mask[..., :, -1] = 1.0
        side_scores = torch.stack(
            (
                region_errors[..., 0, :].mean(),
                region_errors[..., -1, :].mean(),
                region_errors[..., :, 0].mean(),
                region_errors[..., :, -1].mean(),
            )
        )
        border_score = side_scores.mean()
        score = (
            balanced_score
            + self.hard_region_weight * hard_score
            + self.border_region_weight * border_score
        )
        hard_region_mask = torch.zeros_like(flat_regions)
        hard_region_mask.scatter_(1, hard_indices, 1.0)
        hard_region_mask = hard_region_mask.view(-1, 1, rows, columns)
        hard_pixel_mask = F.interpolate(hard_region_mask, size=per_pixel.shape[-2:], mode="nearest")
        border_pixel_mask = F.interpolate(border_mask, size=per_pixel.shape[-2:], mode="nearest")
        residual_weight = (
            1.0
            + self.hard_region_weight * hard_pixel_mask
            + self.border_region_weight * border_pixel_mask
        )
        residual_maps = (
            self.coordinate_weight * coordinate,
            self.gradient_weight * gradient,
            self.orientation_weight * orientation,
        )
        residual = torch.cat(
            [(item * reliability * residual_weight).reshape(-1) for item in residual_maps], dim=0
        ) / max(sum((item.numel() for item in residual_maps)) ** 0.5, 1.0)
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "balanced_region_mean": balanced_score,
                "hard_region_mean": hard_score,
                "border_region_mean": border_score,
                "border_top": side_scores[0],
                "border_bottom": side_scores[1],
                "border_left": side_scores[2],
                "border_right": side_scores[3],
                "border_side_spread": side_scores.max() - side_scores.min(),
                "border_region_weight": score.new_tensor(self.border_region_weight),
                "coordinate_locked_structure": coordinate.mean(),
                "normalized_gradient_magnitude": gradient.mean(),
                "gradient_orientation": orientation.mean(),
                "mean_reliability": reliability.mean(),
                "hard_region_count": score.new_tensor(hard_count),
                "region_rows": score.new_tensor(rows),
                "region_columns": score.new_tensor(columns),
                **nuisance_terms,
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)
