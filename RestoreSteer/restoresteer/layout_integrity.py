from __future__ import annotations

import torch
import torch.nn.functional as F


def _to_luminance(value: torch.Tensor) -> torch.Tensor:
    value_01 = ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    weights = value_01.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value_01 * weights).sum(dim=1, keepdim=True)


def _odd_kernel(limit: int, preferred: int) -> int:
    value = min(int(limit), int(preferred))
    if value % 2 == 0:
        value -= 1
    return max(value, 3)


def _sobel(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kernel_x = (
        value.new_tensor(((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))).view(1, 1, 3, 3)
        / 8.0
    )
    kernel_y = kernel_x.transpose(-1, -2)
    return (F.conv2d(value, kernel_x, padding=1), F.conv2d(value, kernel_y, padding=1))


class DegradationInvariantLayoutObserver:
    """Compute fixed-coordinate, contrast-normalized features at the LR aspect ratio."""

    name = "degradation_invariant_layout_integrity"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(self, observation, analysis_long_side) -> None:
        self.observation = observation.detach().float()
        self.analysis_long_side = int(analysis_long_side)

    def _common_grid(self, candidate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        observation = self.observation.to(candidate).float()
        target_size = tuple((int(v) for v in observation.shape[-2:]))
        candidate_common = F.interpolate(
            candidate.float(), size=target_size, mode="bicubic", align_corners=False, antialias=True
        )
        return (observation, candidate_common)

    def _analysis_size(self, height: int, width: int) -> tuple[int, int]:
        scale = min(1.0, self.analysis_long_side / max(height, width))
        return (max(32, round(height * scale)), max(32, round(width * scale)))

    def _features(self, value: torch.Tensor) -> torch.Tensor:
        luminance = _to_luminance(value)
        height, width = luminance.shape[-2:]
        kernel = _odd_kernel(min(height, width), 15)
        local_mean = F.avg_pool2d(luminance, kernel_size=kernel, stride=1, padding=kernel // 2)
        centered = luminance - local_mean
        local_var = F.avg_pool2d(
            centered.square(), kernel_size=kernel, stride=1, padding=kernel // 2
        )
        local_norm = centered / (local_var + 0.01**2).sqrt()
        grad_x, grad_y = _sobel(local_mean)
        magnitude = (grad_x.square() + grad_y.square() + 1e-06).sqrt()
        direction_x = grad_x / (magnitude + 0.02)
        direction_y = grad_y / (magnitude + 0.02)
        coarse_kernel = _odd_kernel(min(height, width), 31)
        coarse = F.avg_pool2d(
            luminance, kernel_size=coarse_kernel, stride=1, padding=coarse_kernel // 2
        )
        coarse = (coarse - coarse.mean(dim=(-2, -1), keepdim=True)) / coarse.std(
            dim=(-2, -1), keepdim=True
        ).clamp_min(0.03)
        magnitude = magnitude / magnitude.mean(dim=(-2, -1), keepdim=True).clamp_min(0.01)
        return torch.cat(
            (local_norm.clamp(-4, 4), direction_x, direction_y, magnitude, coarse), dim=1
        )

    def _feature_pair(self, candidate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        observation, candidate_common = self._common_grid(candidate)
        height, width = observation.shape[-2:]
        size = self._analysis_size(height, width)
        observation = F.interpolate(observation, size=size, mode="bilinear", align_corners=False)
        candidate_common = F.interpolate(
            candidate_common, size=size, mode="bilinear", align_corners=False
        )
        return (self._features(observation), self._features(candidate_common))

    @staticmethod
    def _edge_moments(edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = edge.shape[-2:]
        ys = torch.linspace(-1.0, 1.0, height, device=edge.device)
        xs = torch.linspace(-1.0, 1.0, width, device=edge.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coordinates = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        weights = edge[0, 0].clamp_min(0).reshape(-1) + 0.0001
        weights = weights / weights.sum()
        center = (weights[:, None] * coordinates).sum(dim=0)
        radius = (
            (weights * (coordinates - center).square().sum(dim=1)).sum().clamp_min(1e-06).sqrt()
        )
        return (center, radius)
