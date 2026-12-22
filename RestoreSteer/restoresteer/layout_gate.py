from __future__ import annotations

import torch
import torch.nn.functional as F

from .layout_integrity import DegradationInvariantLayoutObserver
from .scores import CompatibilityResult


class FixedCoordinateLayoutGateEnergy:
    """Measure layout drift without allowing cross-coordinate patch matches.

    Repeated windows, bricks, or fan blades make free patch matching report a
    deceptively good score after a crop or translation. This gate compares
    degradation-tolerant features at the same normalized coordinates and adds
    whole-frame edge center/radius and coarse occupancy discrepancies. It is
    read-only and never supplies an RGB projection or a warp objective.
    """

    name = "fixed_coordinate_global_layout_certificate"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(self, observation, analysis_long_side=192) -> None:
        self.observer = DegradationInvariantLayoutObserver(observation, analysis_long_side)

    def set_native_reference(self, candidate: torch.Tensor) -> None:
        del candidate

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        reference, current = self.observer._feature_pair(candidate)
        weights = current.new_tensor((0.2, 0.1, 0.1, 0.25, 0.35))
        difference = current - reference
        coordinate_error = (
            torch.sqrt(difference.square() + 0.0001) * weights.view(1, -1, 1, 1)
        ).mean()
        reference_edge = reference[:, 3:4].clamp_min(0)
        current_edge = current[:, 3:4].clamp_min(0)
        reference_center, reference_radius = self.observer._edge_moments(reference_edge)
        current_center, current_radius = self.observer._edge_moments(current_edge)
        translation_error = (reference_center - current_center).square().sum().sqrt()
        log_scale_error = (current_radius / reference_radius).clamp_min(1e-06).log().abs()
        reference_grid = F.adaptive_avg_pool2d(reference_edge, (6, 8)).flatten(1)
        current_grid = F.adaptive_avg_pool2d(current_edge, (6, 8)).flatten(1)
        reference_grid = reference_grid / reference_grid.sum(dim=1, keepdim=True).clamp_min(1e-06)
        current_grid = current_grid / current_grid.sum(dim=1, keepdim=True).clamp_min(1e-06)
        occupancy_error = (reference_grid - current_grid).abs().mean()
        score = coordinate_error + 1.5 * log_scale_error + translation_error + 2.0 * occupancy_error
        residual = torch.cat(
            (
                (difference * weights.sqrt().view(1, -1, 1, 1)).reshape(-1),
                log_scale_error.reshape(1),
                translation_error.reshape(1),
                occupancy_error.reshape(1),
            )
        ) / max(difference.numel() ** 0.5, 1.0)
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "fixed_coordinate_error": coordinate_error,
                "fixed_grid_occupancy_error": occupancy_error,
                "log_scale_error": log_scale_error,
                "translation_error": translation_error,
                "cross_coordinate_matching_enabled": score.new_zeros(()),
            },
        )

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self.evaluate(candidate)
