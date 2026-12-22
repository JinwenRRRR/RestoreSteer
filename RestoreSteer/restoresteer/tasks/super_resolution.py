from __future__ import annotations

import torch
import torch.nn.functional as F

from ..regions import RegionBalancedStructureEnergy
from ..scores import CompatibilityResult


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _to_neg1(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(0.0, 1.0) * 2.0 - 1.0


def _charbonnier(value: torch.Tensor, epsilon: float) -> torch.Tensor:
    return torch.sqrt(value.square() + epsilon * epsilon) - epsilon


class SRHardProjectedFlowEnergy:
    """Native-LR fidelity plus a hard projected endpoint proposal.

    ``project_endpoint`` implements the approximate decomposition

        x_target = B y + alpha (I - B A) x_q

    followed by iterative back-projection.  ``A`` is antialiased bicubic x4
    downsampling and ``B`` is bicubic lifting.  The projection is a proxy for
    RealSR capture, but unlike a soft score it explicitly replaces the
    observable component with information from the input LR.
    """

    name = "sr_hard_observable_projection"
    operator_is_proxy = True
    operator_is_learned = False
    enforce_after_local_warp = True

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        nullspace_strength: float = 0.5,
        projection_iterations: int = 8,
        structure_weight: float = 0.15,
        target_weight: float = 1.0,
        proximal_weight: float = 0.02,
        scale_floor_structure: float = 0.05,
        scale_floor_pixel: float = 0.01,
        epsilon: float = 0.001,
        adaptive_hard_transport: bool = False,
        hard_transport_start_fraction: float = 0.65,
        hard_transport_score_threshold: float = 1.0,
        hard_transport_minimum_relative_gain: float = 0.5,
        **structure_kwargs,
    ) -> None:
        self.observation = observation.detach().float()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        observation_size = (int(self.observation.shape[-1]), int(self.observation.shape[-2]))
        expected = (observation_size[0] * 4, observation_size[1] * 4)
        if self.output_size != expected:
            raise ValueError(
                f"SR hard projection requires exact x4 geometry, got observation={observation_size}, output={self.output_size}"
            )
        if not 0.0 <= nullspace_strength <= 1.0:
            raise ValueError("nullspace strength must lie in [0,1]")
        if projection_iterations <= 0:
            raise ValueError("projection iterations must be positive")
        if min(structure_weight, target_weight, proximal_weight) < 0:
            raise ValueError("projection objective weights must be non-negative")
        if (
            not 0.0 <= hard_transport_start_fraction <= 1.0
            or hard_transport_score_threshold < 0.0
            or (not 0.0 <= hard_transport_minimum_relative_gain <= 1.0)
        ):
            raise ValueError("invalid adaptive hard-transport settings")
        self.nullspace_strength = float(nullspace_strength)
        self.projection_iterations = int(projection_iterations)
        self.structure_weight = float(structure_weight)
        self.target_weight = float(target_weight)
        self.proximal_weight = float(proximal_weight)
        self.scale_floor_structure = float(scale_floor_structure)
        self.scale_floor_pixel = float(scale_floor_pixel)
        self.epsilon = float(epsilon)
        self.adaptive_hard_transport = bool(adaptive_hard_transport)
        self.hard_transport_start_fraction = float(hard_transport_start_fraction)
        self.hard_transport_score_threshold = float(hard_transport_score_threshold)
        self.hard_transport_minimum_relative_gain = float(hard_transport_minimum_relative_gain)
        self.structure = RegionBalancedStructureEnergy(
            observation=observation,
            task="BLUR",
            output_size=observation_size,
            maximum_native_transport_ratio=0.0,
            **structure_kwargs,
        )
        self._structure_scale: torch.Tensor | None = None
        self._pixel_scale: torch.Tensor | None = None
        self._projection_target: torch.Tensor | None = None

    def adaptive_transport_endpoint_scales(
        self,
        step_one_based: int,
        num_steps: int,
        current_score: float,
        full_realization_score: float,
    ) -> tuple[float, ...]:
        if not self.adaptive_hard_transport:
            return ()
        progress = (int(step_one_based) - 1) / max(int(num_steps) - 1, 1)
        relative_gain = (float(current_score) - float(full_realization_score)) / max(
            float(current_score), 1e-12
        )
        severe = (
            progress >= self.hard_transport_start_fraction
            and float(current_score) >= self.hard_transport_score_threshold
            and (relative_gain >= self.hard_transport_minimum_relative_gain)
        )
        return (1.0, 0.75, 0.5, 0.25) if severe else ()

    def project_to_lr_01(self, candidate_01: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            candidate_01.float(),
            size=tuple(self.observation.shape[-2:]),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )

    def lift_to_hr_01(self, lr_01: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            lr_01.float(),
            size=(self.output_size[1], self.output_size[0]),
            mode="bicubic",
            align_corners=False,
        )

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        candidate_01 = _to_01(candidate)
        observation_01 = _to_01(self.observation.to(candidate_01))
        lifted_observation = self.lift_to_hr_01(observation_01)
        lifted_prediction = self.lift_to_hr_01(self.project_to_lr_01(candidate_01))
        null_component = candidate_01 - lifted_prediction
        projected = (lifted_observation + self.nullspace_strength * null_component).clamp(0.0, 1.0)
        for _ in range(self.projection_iterations):
            residual = observation_01 - self.project_to_lr_01(projected)
            projected = (projected + self.lift_to_hr_01(residual)).clamp(0.0, 1.0)
        return _to_neg1(projected)

    def _components(
        self, candidate: torch.Tensor
    ) -> tuple[CompatibilityResult, torch.Tensor, torch.Tensor]:
        prediction_01 = self.project_to_lr_01(_to_01(candidate))
        observation_01 = _to_01(self.observation.to(prediction_01))
        pixel_residual = prediction_01 - observation_01
        pixel = _charbonnier(pixel_residual, self.epsilon).mean()
        structure_result = self.structure(_to_neg1(prediction_01))
        return (structure_result, pixel_residual, pixel)

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        with torch.inference_mode(False), torch.no_grad():
            native = native_endpoint.detach().clone().float()
            structure_result, _, pixel = self._components(native)
            if self._structure_scale is None:
                self._structure_scale = native.new_tensor(
                    max(float(structure_result.score.item()), self.scale_floor_structure)
                )
            if self._pixel_scale is None:
                self._pixel_scale = native.new_tensor(
                    max(float(pixel.item()), self.scale_floor_pixel)
                )
            self._projection_target = self.project_endpoint(native).detach().clone()

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        structure_result, pixel_residual, pixel = self._components(candidate)
        structure_scale = (
            self._structure_scale.to(candidate)
            if self._structure_scale is not None
            else structure_result.score.detach().clamp_min(self.scale_floor_structure)
        )
        pixel_scale = (
            self._pixel_scale.to(candidate)
            if self._pixel_scale is not None
            else pixel.detach().clamp_min(self.scale_floor_pixel)
        )
        normalized_structure = structure_result.score / structure_scale
        score = pixel + self.structure_weight * pixel_scale * normalized_structure
        residual = torch.cat(
            (
                pixel_residual.reshape(-1),
                (self.structure_weight * pixel_scale / structure_scale).sqrt()
                * structure_result.residual,
            ),
            dim=0,
        )
        residual = residual / max(residual.numel() ** 0.5, 1.0)
        terms = {
            "native_lr_pixel_l1": pixel_residual.abs().mean(),
            "native_lr_pixel_charbonnier": pixel,
            "normalized_native_lr_structure": normalized_structure,
            "nullspace_strength": score.new_tensor(self.nullspace_strength),
        }
        for key, value in structure_result.terms.items():
            terms[f"structure_{key}"] = value
        return CompatibilityResult(score=score, residual=residual, terms=terms)

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = SRHardProjectedFlowEnergy(
        observation=observation,
        output_size=size,
        nullspace_strength=1.0,
        projection_iterations=8,
        structure_weight=0.0,
        target_weight=0.0,
        proximal_weight=0.0,
        analysis_max_side=512,
        local_normalization_kernel=17,
        fine_structure_kernel=5,
        coarse_structure_kernel=13,
        coordinate_weight=1.0,
        gradient_weight=0.35,
        orientation_weight=0.2,
        common_blur_kernel=5,
        region_rows=9,
        region_columns=16,
        hard_region_fraction=0.2,
        hard_region_weight=1.0,
        reliability_floor=0.5,
    )
    first = SRHardProjectedFlowEnergy(
        observation=observation,
        output_size=size,
        nullspace_strength=1.0,
        projection_iterations=8,
        structure_weight=0.0,
        target_weight=0.0,
        proximal_weight=0.0,
        adaptive_hard_transport=True,
    )
    return (first, later)
