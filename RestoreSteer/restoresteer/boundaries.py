from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _luminance(value: torch.Tensor) -> torch.Tensor:
    weights = value.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value * weights).sum(dim=1, keepdim=True)


def _bounded_size(height: int, width: int, maximum: int) -> tuple[int, int]:
    scale = min(1.0, float(maximum) / max(height, width))
    return (max(16, round(height * scale)), max(16, round(width * scale)))


def _odd_kernel(value: int, height: int, width: int) -> int:
    kernel = min(max(1, int(value)), height - 1, width - 1)
    if kernel % 2 == 0:
        kernel -= 1
    return max(1, kernel)


def _reflect_average(value: torch.Tensor, kernel: int) -> torch.Tensor:
    kernel = _odd_kernel(kernel, value.shape[-2], value.shape[-1])
    if kernel == 1:
        return value
    padding = kernel // 2
    return F.avg_pool2d(
        F.pad(value, (padding, padding, padding, padding), mode="reflect"), kernel, stride=1
    )


def _resize(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if value.shape[-2:] == size:
        return value
    return F.interpolate(value, size=size, mode="bilinear", align_corners=False)


@dataclass(frozen=True)
class StructureBoundaryPreset:
    task: str
    log_luminance: bool
    observation_scale: int


_PRESETS = {
    "BLUR": StructureBoundaryPreset("BLUR", False, 1),
    "LOW_LIGHT": StructureBoundaryPreset("LOW_LIGHT", True, 1),
    "SUPER_RESOLUTION": StructureBoundaryPreset("SUPER_RESOLUTION", False, 4),
    "NOISE": StructureBoundaryPreset("NOISE", False, 1),
    "HAZE": StructureBoundaryPreset("HAZE", False, 1),
    "COLORIZATION": StructureBoundaryPreset("COLORIZATION", False, 1),
}


class StructureBoundaryEnergy:
    """Exact-coordinate nuisance-quotient structure comparison.

    No local correspondence search is performed.  A shifted object therefore
    cannot hide the displacement by matching a neighbour.  RGB colour and
    absolute exposure are absent from the objective by construction.
    """

    name = "degradation_invariant_structure_boundary"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(
        self,
        observation: torch.Tensor,
        task: str,
        output_size: tuple[int, int],
        analysis_max_side: int = 512,
        local_normalization_kernel: int = 17,
        fine_structure_kernel: int = 5,
        coarse_structure_kernel: int = 13,
        coordinate_weight: float = 1.0,
        gradient_weight: float = 0.35,
        orientation_weight: float = 0.2,
        maximum_native_transport_ratio: float = 1.0,
    ) -> None:
        task = str(task).upper()
        if task not in _PRESETS:
            raise ValueError(f"unsupported structure-boundary task: {task}")
        kernels = (local_normalization_kernel, fine_structure_kernel, coarse_structure_kernel)
        if any((kernel <= 0 or kernel % 2 == 0 for kernel in kernels)):
            raise ValueError("structure kernels must be positive odd integers")
        weights = (coordinate_weight, gradient_weight, orientation_weight)
        if any((weight < 0 for weight in weights)) or sum(weights) <= 0:
            raise ValueError("structure weights must be non-negative and non-zero")
        if analysis_max_side < 32 or maximum_native_transport_ratio < 0:
            raise ValueError("invalid structure analysis size or transport ratio")
        self.observation = observation.detach().float()
        self.task = task
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.analysis_max_side = int(analysis_max_side)
        self.local_normalization_kernel = int(local_normalization_kernel)
        self.fine_structure_kernel = int(fine_structure_kernel)
        self.coarse_structure_kernel = int(coarse_structure_kernel)
        self.coordinate_weight = float(coordinate_weight)
        self.gradient_weight = float(gradient_weight)
        self.orientation_weight = float(orientation_weight)
        self.maximum_native_transport_ratio = float(maximum_native_transport_ratio)
        self.preset = _PRESETS[task]

    @staticmethod
    def _gradients(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dy = value[..., 1:, :] - value[..., :-1, :]
        dx = value[..., :, 1:] - value[..., :, :-1]
        dy = F.pad(dy, (0, 0, 0, 1), mode="replicate")
        dx = F.pad(dx, (0, 1, 0, 0), mode="replicate")
        return (dy, dx)

    def _normalized_structure(
        self, value_neg1: torch.Tensor, analysis_size: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gray = _luminance(_to_01(value_neg1))
        if self.preset.log_luminance:
            gray = torch.log(gray + 0.02)
        gray = _resize(gray, analysis_size)
        fine = _reflect_average(gray, self.fine_structure_kernel)
        coarse = _reflect_average(gray, self.coarse_structure_kernel)
        local_mean = _reflect_average(coarse, self.local_normalization_kernel)
        centered = coarse - local_mean
        local_variance = _reflect_average(centered.square(), self.local_normalization_kernel)
        normalized = torch.tanh(centered / torch.sqrt(local_variance + 0.0001))
        band = torch.tanh((fine - coarse) / torch.sqrt(local_variance + 0.0001))
        dy, dx = self._gradients(normalized)
        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-06)
        direction_x = dx / magnitude
        direction_y = dy / magnitude
        magnitude = torch.tanh(magnitude / (_reflect_average(magnitude, 9) + 0.02))
        coordinate = torch.cat((normalized, 0.5 * band), dim=1)
        direction = torch.cat((direction_x, direction_y), dim=1)
        return (coordinate, magnitude, direction, magnitude.detach())

    def _fields(
        self, candidate: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        observation = self.observation.to(candidate)
        candidate_h, candidate_w = candidate.shape[-2:]
        analysis_size = _bounded_size(candidate_h, candidate_w, self.analysis_max_side)
        observation_fields = self._normalized_structure(observation, analysis_size)
        candidate_fields = self._normalized_structure(candidate, analysis_size)
        obs_coordinate, obs_magnitude, obs_direction, reliability = observation_fields
        cand_coordinate, cand_magnitude, cand_direction, _ = candidate_fields
        reliability_median = reliability.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
        reliability = (reliability / (reliability_median + 0.0001)).clamp(0.05, 2.0)
        return (
            obs_coordinate,
            cand_coordinate,
            obs_magnitude,
            cand_magnitude,
            obs_direction,
            cand_direction,
            reliability,
        )
