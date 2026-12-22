from __future__ import annotations
import torch
import torch.nn.functional as F
from .scores import CompatibilityResult


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _to_neg1(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(0.0, 1.0) * 2.0 - 1.0


def _luminance(value_01: torch.Tensor) -> torch.Tensor:
    weights = value_01.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value_01 * weights).sum(dim=1, keepdim=True)


def _pyramid_smooth(value: torch.Tensor, factor: int) -> torch.Tensor:
    height, width = value.shape[-2:]
    reduced = F.interpolate(
        value, size=(max(1, height // factor), max(1, width // factor)), mode="area"
    )
    return F.interpolate(reduced, size=(height, width), mode="bilinear", align_corners=False)


def _charbonnier(value: torch.Tensor, epsilon: float = 0.001) -> torch.Tensor:
    return torch.sqrt(value.square() + epsilon * epsilon) - epsilon


class BlurGlobalProjectionEnergy:
    """Lock the common low-frequency RGB frame without copying input blur."""

    name = "blur_global_common_band_projection"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        nullspace_strength: float = 1.0,
        projection_iterations: int = 4,
        global_factor: int = 8,
    ) -> None:
        self.observation = observation.detach().float()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Blur global projection requires equal input/output size")
        if not 0 <= nullspace_strength <= 1 or projection_iterations <= 0:
            raise ValueError("invalid Blur projection settings")
        if global_factor <= 1:
            raise ValueError("global factor must be greater than one")
        self.nullspace_strength = float(nullspace_strength)
        self.projection_iterations = int(projection_iterations)
        self.global_factor = int(global_factor)

    def _observable(self, value_01: torch.Tensor) -> torch.Tensor:
        return _pyramid_smooth(value_01, self.global_factor)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        candidate_01 = _to_01(candidate)
        observation_01 = _to_01(self.observation.to(candidate_01))
        target_observable = self._observable(observation_01)
        candidate_observable = self._observable(candidate_01)
        null_component = candidate_01 - candidate_observable
        projected = (target_observable + self.nullspace_strength * null_component).clamp(0.0, 1.0)
        for _ in range(self.projection_iterations):
            projected = (projected + target_observable - self._observable(projected)).clamp(
                0.0, 1.0
            )
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        candidate_observable = self._observable(_to_01(candidate))
        target = self._observable(_to_01(self.observation.to(candidate)))
        difference = candidate_observable - target
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / max(difference.numel() ** 0.5, 1.0)
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "common_band_rgb_l1": difference.abs().mean(),
                "global_factor": score.new_tensor(self.global_factor),
                "nullspace_strength": score.new_tensor(self.nullspace_strength),
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


class LowLightGlobalProjectionEnergy:
    """Lock exposure-invariant global reflectance while retaining Qwen light."""

    name = "lowlight_global_reflectance_projection"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        nullspace_strength: float = 1.0,
        projection_iterations: int = 4,
        illumination_factor: int = 16,
        structure_factor: int = 4,
        epsilon: float = 0.02,
    ) -> None:
        self.observation = observation.detach().float()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Low-light global projection requires equal geometry")
        if not 0 <= nullspace_strength <= 1 or projection_iterations <= 0:
            raise ValueError("invalid Low-light projection settings")
        if not 1 < structure_factor < illumination_factor:
            raise ValueError("require 1 < structure factor < illumination factor")
        self.nullspace_strength = float(nullspace_strength)
        self.projection_iterations = int(projection_iterations)
        self.illumination_factor = int(illumination_factor)
        self.structure_factor = int(structure_factor)
        self.epsilon = float(epsilon)

    def _log_luminance(self, value_neg1: torch.Tensor) -> torch.Tensor:
        return torch.log(_luminance(_to_01(value_neg1)) + self.epsilon)

    def _components(
        self, value_neg1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_luminance = self._log_luminance(value_neg1)
        illumination = _pyramid_smooth(log_luminance, self.illumination_factor)
        reflectance = log_luminance - illumination
        structure_raw = _pyramid_smooth(reflectance, self.structure_factor)
        structure_dc = structure_raw.mean(dim=(-2, -1), keepdim=True)
        illumination = illumination + structure_dc
        global_structure = structure_raw - structure_dc
        detail = reflectance - structure_raw
        return (illumination, global_structure, detail)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        native_01 = _to_01(candidate)
        native_luminance = _luminance(native_01)
        illumination, _, native_detail = self._components(candidate)
        _, observation_structure, _ = self._components(self.observation.to(candidate))
        target_log_luminance = (
            illumination + observation_structure + self.nullspace_strength * native_detail
        )
        target_luminance = (torch.exp(target_log_luminance) - self.epsilon).clamp(0.0, 1.0)
        native_mean = native_luminance.mean(dim=(-2, -1), keepdim=True)
        target_luminance = (
            target_luminance
            * native_mean
            / target_luminance.mean(dim=(-2, -1), keepdim=True).clamp_min(0.0001)
        ).clamp(0.0, 1.0)
        ratio = target_luminance / native_luminance.clamp_min(0.001)
        projected = (native_01 * ratio).clamp(0.0, 1.0)
        for _ in range(self.projection_iterations - 1):
            projected_neg1 = _to_neg1(projected)
            current_illumination, _, current_detail = self._components(projected_neg1)
            corrected_log = (
                current_illumination
                + observation_structure
                + self.nullspace_strength * current_detail
            )
            corrected_luminance = (torch.exp(corrected_log) - self.epsilon).clamp(0.0, 1.0)
            corrected_luminance = (
                corrected_luminance
                * native_mean
                / corrected_luminance.mean(dim=(-2, -1), keepdim=True).clamp_min(0.0001)
            ).clamp(0.0, 1.0)
            current_luminance = _luminance(projected).clamp_min(0.001)
            projected = (projected * (corrected_luminance / current_luminance)).clamp(0.0, 1.0)
        projected_luminance = _luminance(projected).clamp_min(0.0001)
        projected = (
            projected
            * native_mean
            / projected_luminance.mean(dim=(-2, -1), keepdim=True).clamp_min(0.0001)
        ).clamp(0.0, 1.0)
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        _, candidate_structure, _ = self._components(candidate)
        _, observation_structure, _ = self._components(self.observation.to(candidate))
        difference = candidate_structure - observation_structure
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / max(difference.numel() ** 0.5, 1.0)
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "exposure_invariant_reflectance_l1": difference.abs().mean(),
                "illumination_factor": score.new_tensor(self.illumination_factor),
                "structure_factor": score.new_tensor(self.structure_factor),
                "nullspace_strength": score.new_tensor(self.nullspace_strength),
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


class JointGlobalLocalEnergy:
    """Scale-normalized conjunction of global and local consistency."""

    name = "joint_global_projection_local_warp_structure"
    operator_is_proxy = False
    operator_is_learned = False

    def __init__(
        self,
        local_energy,
        global_energy,
        global_weight: float = 1.0,
        local_weight: float = 1.0,
        scale_floor: float = 0.001,
    ) -> None:
        if global_weight <= 0 or local_weight <= 0 or scale_floor <= 0:
            raise ValueError("joint energy weights and scale floor must be positive")
        self.local_energy = local_energy
        self.global_energy = global_energy
        self.global_weight = float(global_weight)
        self.local_weight = float(local_weight)
        self.scale_floor = float(scale_floor)
        self.operator_is_proxy = bool(getattr(global_energy, "operator_is_proxy", False))
        self.operator_is_learned = bool(getattr(global_energy, "operator_is_learned", False))
        self.enforce_after_local_warp = bool(
            getattr(global_energy, "enforce_after_local_warp", False)
        )
        self._global_scale: torch.Tensor | None = None
        self._local_scale: torch.Tensor | None = None

    @property
    def require_realized_proposal_gain(self) -> bool:
        """Whether the active global projector needs strict realization validation."""
        return bool(getattr(self.global_energy, "require_realized_proposal_gain", False))

    @property
    def required_realized_gain_retention(self) -> float | None:
        value = getattr(self.global_energy, "required_realized_gain_retention", None)
        return float(value) if value is not None else None

    @property
    def requires_full_endpoint_commit(self) -> bool:
        return bool(getattr(self.global_energy, "requires_full_endpoint_commit", False))

    def hard_projection_diagnostics(self) -> dict:
        diagnostics = getattr(self.global_energy, "hard_projection_diagnostics", None)
        return dict(diagnostics()) if callable(diagnostics) else {}

    def set_intervention_index(self, intervention_index: int) -> None:
        setter = getattr(self.global_energy, "set_intervention_index", None)
        if callable(setter):
            setter(intervention_index)

    def set_control_step(self, one_based_step: int) -> None:
        setter = getattr(self.global_energy, "set_control_step", None)
        if callable(setter):
            setter(one_based_step)

    def observe_realized_endpoint(self, endpoint: torch.Tensor) -> None:
        observer = getattr(self.global_energy, "observe_realized_endpoint", None)
        if callable(observer):
            observer(endpoint)

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        set_global_reference = getattr(self.global_energy, "set_native_reference", None)
        if callable(set_global_reference):
            set_global_reference(native_endpoint)
        if self._global_scale is not None and self._local_scale is not None:
            return
        with torch.inference_mode(False), torch.no_grad():
            native = native_endpoint.detach().clone().float()
            global_result = self.global_energy(native)
            local_result = self.local_energy(native)
            self._global_scale = native.new_tensor(
                max(float(global_result.score.item()), self.scale_floor)
            )
            self._local_scale = native.new_tensor(
                max(float(local_result.score.item()), self.scale_floor)
            )

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        return self.global_energy.project_endpoint(candidate)

    def adaptive_transport_endpoint_scales(
        self,
        step_one_based: int,
        num_steps: int,
        current_score: float,
        full_realization_score: float,
    ) -> tuple[float, ...]:
        policy = getattr(self.global_energy, "adaptive_transport_endpoint_scales", None)
        if not callable(policy):
            return ()
        return tuple(
            policy(
                step_one_based=step_one_based,
                num_steps=num_steps,
                current_score=current_score,
                full_realization_score=full_realization_score,
            )
        )

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        global_result = self.global_energy(candidate)
        local_result = self.local_energy(candidate)
        global_scale = (
            self._global_scale.to(candidate)
            if self._global_scale is not None
            else global_result.score.detach().clamp_min(self.scale_floor)
        )
        local_scale = (
            self._local_scale.to(candidate)
            if self._local_scale is not None
            else local_result.score.detach().clamp_min(self.scale_floor)
        )
        normalized_global = global_result.score / global_scale
        normalized_local = local_result.score / local_scale
        score = self.global_weight * normalized_global + self.local_weight * normalized_local
        residual = torch.cat(
            (
                (self.global_weight / global_scale).sqrt() * global_result.residual,
                (self.local_weight / local_scale).sqrt() * local_result.residual,
            ),
            dim=0,
        )
        terms = {
            "global_score_raw": global_result.score,
            "local_score_raw": local_result.score,
            "global_score_normalized": normalized_global,
            "local_score_normalized": normalized_local,
            "global_weight": score.new_tensor(self.global_weight),
            "local_weight": score.new_tensor(self.local_weight),
        }
        terms.update({f"global_{key}": value for key, value in global_result.terms.items()})
        terms.update({f"local_{key}": value for key, value in local_result.terms.items()})
        return CompatibilityResult(score=score, residual=residual, terms=terms)

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


class FirstInterventionGlobalEnergy:
    """Use a hard global base once, then return to the task projector.

    Both projectors are initialized from the first native endpoint. Their raw
    energies are normalized independently at that same endpoint so switching
    after the first accepted intervention does not introduce an arbitrary
    score-scale jump into ``JointGlobalLocalEnergy``.
    """

    name = "first_intervention_hard_global_then_task_projection"
    enforce_after_local_warp = True

    def __init__(self, first_energy, later_energy, scale_floor=0.001) -> None:
        if scale_floor <= 0:
            raise ValueError("scale_floor must be positive")
        self.first_energy = first_energy
        self.later_energy = later_energy
        self.scale_floor = float(scale_floor)
        self.operator_is_proxy = bool(
            getattr(first_energy, "operator_is_proxy", False)
            or getattr(later_energy, "operator_is_proxy", False)
        )
        self.operator_is_learned = bool(
            getattr(first_energy, "operator_is_learned", False)
            or getattr(later_energy, "operator_is_learned", False)
        )
        self._intervention_index = 0
        self._first_scale: torch.Tensor | None = None
        self._later_scale: torch.Tensor | None = None
        self._best_hard_ratio = 1.0
        self._hard_guard_weight = 1.0

    @property
    def _use_first_energy(self) -> bool:
        return self._intervention_index == 0

    @property
    def active_energy(self):
        return self.first_energy if self._use_first_energy else self.later_energy

    def set_intervention_index(self, intervention_index: int) -> None:
        if intervention_index < 0:
            raise ValueError("intervention_index must be non-negative")
        self._intervention_index = int(intervention_index)
        self._hard_guard_weight = 1.0 if self._intervention_index == 0 else 0.0

    @property
    def require_realized_proposal_gain(self) -> bool:
        first_is_strict = bool(getattr(self.first_energy, "require_realized_proposal_gain", False))
        if self._use_first_energy:
            return first_is_strict
        if first_is_strict and self._hard_guard_weight > 0:
            return True
        return bool(getattr(self.later_energy, "require_realized_proposal_gain", False))

    @property
    def required_realized_gain_retention(self) -> float | None:
        def retention(energy) -> float | None:
            value = getattr(energy, "required_realized_gain_retention", None)
            return float(value) if value is not None else None

        if self._use_first_energy:
            return retention(self.first_energy)
        if self._hard_guard_weight > 0:
            return retention(self.first_energy)
        return retention(self.later_energy)

    @property
    def requires_full_endpoint_commit(self) -> bool:
        return bool(getattr(self.active_energy, "requires_full_endpoint_commit", False))

    def hard_projection_diagnostics(self) -> dict:
        diagnostics = getattr(self.first_energy, "hard_projection_diagnostics", None)
        return dict(diagnostics()) if callable(diagnostics) else {}

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        for energy in (self.first_energy, self.later_energy):
            setter = getattr(energy, "set_native_reference", None)
            if callable(setter):
                setter(native_endpoint)
        if self._first_scale is None or self._later_scale is None:
            with torch.inference_mode(False), torch.no_grad():
                native = native_endpoint.detach().clone().float()
                first_result = self.first_energy(native)
                later_result = self.later_energy(native)
                self._first_scale = native.new_tensor(
                    max(float(first_result.score.item()), self.scale_floor)
                )
                self._later_scale = native.new_tensor(
                    max(float(later_result.score.item()), self.scale_floor)
                )
        if self._intervention_index > 0:
            assert self._first_scale is not None
            with torch.inference_mode(False), torch.no_grad():
                hard_result = self.first_energy(native_endpoint.detach().clone().float())
                hard_ratio = float(
                    (hard_result.score / self._first_scale.to(hard_result.score)).item()
                )
            if hard_ratio < self._best_hard_ratio:
                self._best_hard_ratio = hard_ratio
            recoverable_range = max(1.0 - self._best_hard_ratio, 1e-06)
            self._hard_guard_weight = min(
                1.0, max(0.0, (hard_ratio - self._best_hard_ratio) / recoverable_range)
            )

    def observe_realized_endpoint(self, endpoint: torch.Tensor) -> None:
        if self._first_scale is None:
            return
        with torch.inference_mode(False), torch.no_grad():
            hard_result = self.first_energy(endpoint.detach().clone().float())
            ratio = float((hard_result.score / self._first_scale.to(hard_result.score)).item())
        self._best_hard_ratio = min(self._best_hard_ratio, ratio)
        observer = getattr(self.first_energy, "observe_realized_endpoint", None)
        if callable(observer):
            observer(endpoint)
        if bool(getattr(self.later_energy, "observe_first_realized_endpoint", False)):
            later_observer = getattr(self.later_energy, "observe_realized_endpoint", None)
            if callable(later_observer):
                later_observer(endpoint)

    @property
    def _continuous_rgb_projection_weight(self) -> float:
        return min(1.0, max(self._hard_guard_weight, 0.0))

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        if self._use_first_energy:
            return self.first_energy.project_endpoint(candidate)
        task_projected = self.later_energy.project_endpoint(candidate)
        if self._hard_guard_weight <= 0:
            return task_projected
        hard_projected = self.first_energy.project_endpoint(candidate)
        return torch.lerp(task_projected, hard_projected, self._continuous_rgb_projection_weight)

    def adaptive_transport_endpoint_scales(
        self,
        step_one_based: int,
        num_steps: int,
        current_score: float,
        full_realization_score: float,
    ) -> tuple[float, ...]:
        energies = [self.active_energy]
        if not self._use_first_energy and self._hard_guard_weight > 0:
            energies.append(self.first_energy)
        scales: set[float] = set()
        for energy in energies:
            policy = getattr(energy, "adaptive_transport_endpoint_scales", None)
            if callable(policy):
                scales.update(
                    (
                        float(value)
                        for value in policy(
                            step_one_based=step_one_based,
                            num_steps=num_steps,
                            current_score=current_score,
                            full_realization_score=full_realization_score,
                        )
                    )
                )
        return tuple(sorted(scales, reverse=True))

    @staticmethod
    def _normalize_result(result: CompatibilityResult, scale: torch.Tensor) -> CompatibilityResult:
        scale = scale.to(result.score)
        return CompatibilityResult(
            score=result.score / scale, residual=result.residual / scale.sqrt(), terms=result.terms
        )

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        if self._first_scale is None or self._later_scale is None:
            self.set_native_reference(candidate)
        assert self._first_scale is not None and self._later_scale is not None
        if self._use_first_energy:
            raw_result = self.first_energy(candidate)
            result = self._normalize_result(raw_result, self._first_scale)
            hard_weight = 1.0
            terms = dict(raw_result.terms)
            active_raw_score = raw_result.score
            active_scale = self._first_scale.to(candidate)
        else:
            later_raw = self.later_energy(candidate)
            later = self._normalize_result(later_raw, self._later_scale)
            hard_weight = self._hard_guard_weight
            if hard_weight > 0:
                hard_raw = self.first_energy(candidate)
                hard = self._normalize_result(hard_raw, self._first_scale)
                result = CompatibilityResult(
                    score=(1.0 - hard_weight) * later.score + hard_weight * hard.score,
                    residual=torch.cat(
                        (
                            (1.0 - hard_weight) ** 0.5 * later.residual,
                            hard_weight**0.5 * hard.residual,
                        ),
                        dim=0,
                    ),
                    terms={},
                )
                terms = {
                    **later_raw.terms,
                    **{f"hard_guard_{key}": value for key, value in hard_raw.terms.items()},
                }
                active_raw_score = (
                    1.0 - hard_weight
                ) * later_raw.score + hard_weight * hard_raw.score
                active_scale = result.score.new_tensor(1.0)
            else:
                result = later
                terms = dict(later_raw.terms)
                active_raw_score = later_raw.score
                active_scale = self._later_scale.to(candidate)
        return CompatibilityResult(
            score=result.score,
            residual=result.residual,
            terms={
                **terms,
                "first_hard_global_active": result.score.new_tensor(float(self._use_first_energy)),
                "hard_global_guard_weight": result.score.new_tensor(hard_weight),
                "active_global_raw_score": active_raw_score,
                "active_global_native_scale": active_scale,
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)
