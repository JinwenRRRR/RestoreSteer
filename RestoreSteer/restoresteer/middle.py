from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .energies import LowLightGlobalProjectionEnergy
from .scores import CompatibilityResult


def _normalize_task(task: str) -> str:
    value = str(task).upper().replace("-", "_")
    if value == "LOWLIGHT":
        return "LOW_LIGHT"
    if value == "SR":
        return "SUPER_RESOLUTION"
    return value


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _to_neg1(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(0.0, 1.0) * 2.0 - 1.0


def _coarse_lift(value: torch.Tensor, factor: int) -> torch.Tensor:
    height, width = value.shape[-2:]
    coarse = F.interpolate(
        value, size=(max(2, height // factor), max(2, width // factor)), mode="area"
    )
    return F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)


def _local_mean(value: torch.Tensor, kernel: int) -> torch.Tensor:
    radius = kernel // 2
    return F.avg_pool2d(
        F.pad(value, (radius, radius, radius, radius), mode="reflect"), kernel, stride=1
    )


def _luminance(value: torch.Tensor) -> torch.Tensor:
    weights = value.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value * weights).sum(dim=1, keepdim=True)


def _gradient_magnitude(value: torch.Tensor) -> torch.Tensor:
    dx = F.pad(value[..., :, 1:] - value[..., :, :-1], (0, 1, 0, 0))
    dy = F.pad(value[..., 1:, :] - value[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-12)


class MiddleTaskCleanProposal:
    """Stage-aware clean proposal with an unchanged baseline score model."""

    name = "adaptive_middle_task_clean_domain_proposal"

    def __init__(
        self,
        *,
        base_energy: Any,
        observation: torch.Tensor,
        task: str,
        middle_start_step: int = 15,
        late_step: int = 25,
        noise_observable_factor: int = 8,
        noise_regression_kernel: int = 9,
        noise_removal_strength: float = 1.0,
        lowlight_residual_factor: int = 8,
        lowlight_maximum_gain: float = 4.0,
    ) -> None:
        if base_energy is None:
            raise ValueError("base energy is required")
        if not callable(getattr(base_energy, "project_endpoint", None)):
            raise TypeError("base energy must provide project_endpoint()")
        if middle_start_step <= 0 or late_step <= middle_start_step:
            raise ValueError("expected 0 < middle_start_step < late_step")
        if noise_observable_factor <= 1 or lowlight_residual_factor <= 1:
            raise ValueError("coarse factors must exceed one")
        if noise_regression_kernel < 3 or noise_regression_kernel % 2 == 0:
            raise ValueError("noise regression kernel must be odd and >= 3")
        if not 0.0 <= noise_removal_strength <= 1.0:
            raise ValueError("noise removal strength must lie in [0, 1]")
        if lowlight_maximum_gain < 1.0:
            raise ValueError("Low-light maximum gain must be at least one")
        self.base_energy = base_energy
        self.observation = observation.detach().float()
        self.task = _normalize_task(task)
        self.middle_start_step = int(middle_start_step)
        self.late_step = int(late_step)
        self.noise_observable_factor = int(noise_observable_factor)
        self.noise_regression_kernel = int(noise_regression_kernel)
        self.noise_removal_strength = float(noise_removal_strength)
        self.lowlight_residual_factor = int(lowlight_residual_factor)
        self.lowlight_maximum_gain = float(lowlight_maximum_gain)
        self._lowlight_structure_projector = (
            LowLightGlobalProjectionEnergy(
                observation=self.observation,
                output_size=(int(self.observation.shape[-1]), int(self.observation.shape[-2])),
                nullspace_strength=1.0,
                projection_iterations=4,
                illumination_factor=16,
                structure_factor=4,
            )
            if self.task == "LOW_LIGHT" and True
            else None
        )
        self.operator_is_proxy = bool(getattr(base_energy, "operator_is_proxy", False))
        self.operator_is_learned = bool(getattr(base_energy, "operator_is_learned", False))
        self._control_step: int | None = None
        self._last_diagnostics: dict[str, float | str] = {}

    @property
    def _middle_active(self) -> bool:
        return bool(
            self._control_step is not None
            and self.middle_start_step <= self._control_step < self.late_step
        )

    def set_control_step(self, one_based_step: int) -> None:
        self._control_step = int(one_based_step)
        setter = getattr(self.base_energy, "set_control_step", None)
        if callable(setter):
            setter(one_based_step)

    def set_intervention_index(self, intervention_index: int) -> None:
        setter = getattr(self.base_energy, "set_intervention_index", None)
        if callable(setter):
            setter(intervention_index)

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        setter = getattr(self.base_energy, "set_native_reference", None)
        if callable(setter):
            setter(native_endpoint)

    def observe_realized_endpoint(self, endpoint: torch.Tensor) -> None:
        observer = getattr(self.base_energy, "observe_realized_endpoint", None)
        if callable(observer):
            observer(endpoint)

    def _aligned_observation(self, candidate: torch.Tensor) -> torch.Tensor:
        observation = self.observation.to(candidate)
        if observation.shape[-2:] != candidate.shape[-2:]:
            observation = F.interpolate(
                observation,
                size=candidate.shape[-2:],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return _to_01(observation)

    @torch.no_grad()
    def _noise_proposal(self, candidate: torch.Tensor) -> torch.Tensor:
        candidate_01 = _to_01(candidate)
        observation_01 = self._aligned_observation(candidate)
        factor = self.noise_observable_factor
        structured_residual = _coarse_lift(candidate_01 - observation_01, factor)
        common_band_candidate = candidate_01 - structured_residual
        observation_high = observation_01 - _coarse_lift(observation_01, factor)
        candidate_high = candidate_01 - _coarse_lift(candidate_01, factor)
        numerator = _local_mean(
            (candidate_high * observation_high).sum(dim=1, keepdim=True),
            self.noise_regression_kernel,
        )
        denominator = _local_mean(
            observation_high.square().sum(dim=1, keepdim=True), self.noise_regression_kernel
        ).clamp_min(1e-08)
        coefficient = (numerator / denominator).clamp(0.0, 1.0)
        coarse_luma = _coarse_lift(_luminance(observation_01), factor)
        edge = _gradient_magnitude(coarse_luma)
        edge_scale = edge.flatten(1).mean(dim=1).view(-1, 1, 1, 1).clamp_min(1e-05)
        nuisance_reliability = torch.exp(-2.0 * edge / edge_scale)
        correlated_carrier = nuisance_reliability * coefficient * observation_high
        projected = common_band_candidate - self.noise_removal_strength * correlated_carrier
        projected = projected.clamp(0.0, 1.0)
        self._last_diagnostics = {
            "middle_task_clean_active": 1.0,
            "middle_task_clean_mode": "noise_input_orthogonal",
            "middle_task_clean_common_band_rms": float(
                structured_residual.square().mean().sqrt().item()
            ),
            "middle_task_clean_correlated_carrier_rms": float(
                correlated_carrier.square().mean().sqrt().item()
            ),
            "middle_task_clean_noise_coefficient_mean": float(coefficient.mean().item()),
        }
        return _to_neg1(projected)

    @torch.no_grad()
    def _lowlight_proposal(self, candidate: torch.Tensor) -> torch.Tensor:
        return self._lowlight_reflectance_positive_gain_proposal(candidate)

    @torch.no_grad()
    def _lowlight_reflectance_positive_gain_proposal(self, candidate: torch.Tensor) -> torch.Tensor:
        structure_projector = self._lowlight_structure_projector
        if structure_projector is None:
            raise RuntimeError("Low-light reflectance projector was not initialized")
        structure_target = structure_projector.project_endpoint(candidate)
        structure_01 = _to_01(structure_target)
        structure_luma = _luminance(structure_01)
        raw_reexposure = self.base_energy.project_endpoint(candidate).detach()
        raw_luma = _luminance(_to_01(raw_reexposure))
        log_gain = _coarse_lift(
            torch.log(raw_luma + 0.01) - torch.log(structure_luma + 0.01),
            self.lowlight_residual_factor,
        ).clamp(0.0, math.log(self.lowlight_maximum_gain))
        target_luma = (structure_luma * torch.exp(log_gain)).clamp(0.0, 1.0)
        ratio = target_luma / structure_luma.clamp_min(0.001)
        projected = (structure_01 * ratio).clamp(0.0, 1.0)
        candidate_luma = _luminance(_to_01(candidate))
        self._last_diagnostics = {
            "middle_task_clean_active": 1.0,
            "middle_task_clean_mode": "lowlight_reflectance_positive_multiplicative_gain",
            "middle_task_clean_candidate_luma_mean": float(candidate_luma.mean().item()),
            "middle_task_clean_structure_luma_mean": float(structure_luma.mean().item()),
            "middle_task_clean_positive_log_gain_mean": float(log_gain.mean().item()),
            "middle_task_clean_positive_log_gain_active_fraction": float(
                (log_gain > 1e-05).float().mean().item()
            ),
            "middle_task_clean_projected_luma_mean": float(_luminance(projected).mean().item()),
        }
        return _to_neg1(projected)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        if not self._middle_active:
            self._last_diagnostics = {
                "middle_task_clean_active": 0.0,
                "middle_task_clean_mode": "baseline",
            }
            return self.base_energy.project_endpoint(candidate)
        if self.task == "NOISE":
            return self._noise_proposal(candidate)
        if self.task == "LOW_LIGHT":
            return self._lowlight_proposal(candidate)
        self._last_diagnostics = {
            "middle_task_clean_active": 1.0,
            "middle_task_clean_mode": "baseline_equivalent",
        }
        return self.base_energy.project_endpoint(candidate)

    def __call__(self, candidate: torch.Tensor):
        evaluator = getattr(self.base_energy, "evaluate", None)
        result = evaluator(candidate) if callable(evaluator) else self.base_energy(candidate)
        if not isinstance(result, CompatibilityResult):
            return result
        terms = dict(result.terms)
        terms["middle_task_clean_proposal"] = result.score.new_tensor(1.0)
        terms["middle_task_clean_window_active"] = result.score.new_tensor(
            float(self._middle_active)
        )
        for key, value in self._last_diagnostics.items():
            if isinstance(value, (float, int)):
                terms[key] = result.score.new_tensor(float(value))
        return CompatibilityResult(score=result.score, residual=result.residual, terms=terms)

    def evaluate(self, candidate: torch.Tensor):
        return self(candidate)

    def diagnostics(self) -> dict[str, float | str]:
        inherited: dict[str, float | str] = {}
        getter = getattr(self.base_energy, "diagnostics", None)
        if callable(getter):
            inherited = dict(getter())
        return {**inherited, **self._last_diagnostics}

    def __getattr__(self, name: str):
        base = self.__dict__.get("base_energy")
        if base is not None and hasattr(base, name):
            return getattr(base, name)
        raise AttributeError(name)
