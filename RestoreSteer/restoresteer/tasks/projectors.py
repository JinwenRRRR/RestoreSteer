from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..scores import CompatibilityResult


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _to_neg1(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(0.0, 1.0) * 2.0 - 1.0


def _luminance(value_01: torch.Tensor) -> torch.Tensor:
    weights = value_01.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value_01 * weights).sum(dim=1, keepdim=True)


def _charbonnier(value: torch.Tensor, epsilon: float = 0.001) -> torch.Tensor:
    return torch.sqrt(value.square() + epsilon * epsilon) - epsilon


def _bounded_grid(height: int, width: int, long_side: int) -> tuple[int, int]:
    scale = min(1.0, float(long_side) / max(height, width))
    return (max(2, round(height * scale)), max(2, round(width * scale)))


def _smooth_to_grid(value: torch.Tensor, long_side: int) -> torch.Tensor:
    size = _bounded_grid(value.shape[-2], value.shape[-1], long_side)
    reduced = F.interpolate(value, size=size, mode="area")
    return F.interpolate(reduced, size=value.shape[-2:], mode="bilinear", align_corners=False)


def _box_mean(value: torch.Tensor, radius: int) -> torch.Tensor:
    kernel = 2 * int(radius) + 1
    padded = F.pad(value, (radius, radius, radius, radius), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1)


def _guided_filter(
    guide: torch.Tensor, source: torch.Tensor, radius: int, epsilon: float
) -> torch.Tensor:
    """Edge-preserving guided filter with a one-channel guide."""
    mean_guide = _box_mean(guide, radius)
    mean_source = _box_mean(source, radius)
    correlation_guide = _box_mean(guide * guide, radius)
    correlation_cross = _box_mean(guide * source, radius)
    variance = correlation_guide - mean_guide.square()
    covariance = correlation_cross - mean_guide * mean_source
    coefficient = covariance / (variance + float(epsilon))
    intercept = mean_source - coefficient * mean_guide
    return _box_mean(coefficient, radius) * guide + _box_mean(intercept, radius)


def _dark_channel_dehaze_anchor(
    observation_01: torch.Tensor,
    dark_kernel: int = 15,
    omega: float = 0.95,
    minimum_transmission: float = 0.15,
    guided_radius: int = 20,
    guided_epsilon: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a coordinate-preserving Haze anchor from the input alone.

    This is the standard dark-channel atmospheric model followed by guided
    transmission refinement.  It never observes the Qwen endpoint, so a Qwen
    hallucination cannot be explained away as a nuisance parameter.
    """
    if dark_kernel % 2 == 0:
        raise ValueError("dark channel kernel must be odd")
    radius = dark_kernel // 2
    channel_minimum = observation_01.min(dim=1, keepdim=True).values
    dark = -F.max_pool2d(-channel_minimum, kernel_size=dark_kernel, stride=1, padding=radius)
    flattened_dark = dark.flatten(2)
    top_count = max(1, math.ceil(flattened_dark.shape[-1] * 0.001))
    top_indices = flattened_dark.topk(top_count, dim=-1).indices
    flattened_rgb = observation_01.flatten(2)
    candidates = torch.gather(flattened_rgb, 2, top_indices.expand(-1, flattened_rgb.shape[1], -1))
    candidate_luminance = _luminance(candidates.unsqueeze(-1)).squeeze(-1)
    selected = candidate_luminance.argmax(dim=-1, keepdim=True)
    airlight = (
        torch.gather(candidates, 2, selected.expand(-1, candidates.shape[1], -1))
        .unsqueeze(-1)
        .clamp_min(0.1)
    )
    normalized = observation_01 / airlight
    normalized_minimum = normalized.min(dim=1, keepdim=True).values
    normalized_dark = -F.max_pool2d(
        -normalized_minimum, kernel_size=dark_kernel, stride=1, padding=radius
    )
    raw_transmission = (1.0 - float(omega) * normalized_dark).clamp(0.0, 1.0)
    refined_transmission = _guided_filter(
        _luminance(observation_01), raw_transmission, guided_radius, guided_epsilon
    ).clamp(float(minimum_transmission), 1.0)
    anchor = ((observation_01 - airlight) / refined_transmission + airlight).clamp(0.0, 1.0)
    return (anchor, refined_transmission, airlight)


def _estimate_noise_sigma(observation_01: torch.Tensor, minimum_sigma: float) -> torch.Tensor:
    kernel = observation_01.new_tensor(((0.5, -0.5), (-0.5, 0.5)))
    weight = kernel.view(1, 1, 2, 2).repeat(observation_01.shape[1], 1, 1, 1)
    response = F.conv2d(observation_01, weight, groups=observation_01.shape[1])
    sigma = response.flatten(2).abs().median(dim=-1).values / 0.6745
    return sigma.view(observation_01.shape[0], -1, 1, 1).clamp_min(float(minimum_sigma))


class _CachedProjector:
    operator_is_proxy = True
    operator_is_learned = False

    def __init__(self, observation: torch.Tensor, output_size: tuple[int, int]) -> None:
        self.observation = observation.detach().clone().float()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self._nuisance_ready = False

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        if self._nuisance_ready:
            return
        with torch.inference_mode(False), torch.no_grad():
            native = native_endpoint.detach().clone().float()
            self._estimate_nuisance(native)
            self._nuisance_ready = True

    def _ensure_nuisance(self, candidate: torch.Tensor) -> None:
        if not self._nuisance_ready:
            self.set_native_reference(candidate)

    def _estimate_nuisance(self, native_endpoint: torch.Tensor) -> None:
        raise NotImplementedError

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


class ColorizationMeanObservationProjector(_CachedProjector):
    """Exact colorization observation model with chroma in the null space.

    FlowSteer defines the grayscale measurement as the arithmetic RGB mean.
    The proximal update therefore changes only the shared achromatic component;
    it never copies the three-channel grayscale input into candidate chroma.
    """

    name = "exact_rgb_mean_colorization_observation"
    operator_is_proxy = False

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        projection_iterations: int = 4,
        projection_strength: float = 1.0,
    ) -> None:
        super().__init__(observation, output_size)
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Colorization observation requires equal geometry")
        if projection_iterations <= 0 or not 0.0 < projection_strength <= 1.0:
            raise ValueError("invalid Colorization projection settings")
        self.projection_iterations = int(projection_iterations)
        self.projection_strength = float(projection_strength)

    def _estimate_nuisance(self, native_endpoint: torch.Tensor) -> None:
        del native_endpoint

    @staticmethod
    def _gray(value_01: torch.Tensor) -> torch.Tensor:
        return value_01.mean(dim=1, keepdim=True)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        observation_gray = self._gray(_to_01(self.observation.to(candidate)))
        projected = _to_01(candidate)
        for _ in range(self.projection_iterations):
            residual = observation_gray - self._gray(projected)
            projected = (projected + self.projection_strength * residual).clamp(0.0, 1.0)
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        observation_gray = self._gray(_to_01(self.observation.to(candidate)))
        candidate_gray = self._gray(_to_01(candidate))
        difference = candidate_gray - observation_gray
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / math.sqrt(max(difference.numel(), 1))
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "colorization_gray_l1": difference.abs().mean(),
                "colorization_gray_rms": difference.square().mean().sqrt(),
            },
        )


class StatisticalNoiseBallProjector(_CachedProjector):
    """Project only residuals outside an estimated noise confidence ball."""

    name = "estimated_noise_statistical_confidence_ball"

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        radius_multiplier: float = 1.25,
        minimum_sigma: float = 0.005,
        region_kernel: int = 17,
    ) -> None:
        super().__init__(observation, output_size)
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Noise confidence ball requires equal geometry")
        if radius_multiplier <= 0 or minimum_sigma <= 0:
            raise ValueError("invalid noise confidence settings")
        if region_kernel <= 0 or region_kernel % 2 == 0:
            raise ValueError("noise region kernel must be positive and odd")
        self.radius_multiplier = float(radius_multiplier)
        self.minimum_sigma = float(minimum_sigma)
        self.region_kernel = int(region_kernel)
        self.sigma: torch.Tensor | None = None

    def _estimate_nuisance(self, native_endpoint: torch.Tensor) -> None:
        del native_endpoint
        self.sigma = _estimate_noise_sigma(_to_01(self.observation), self.minimum_sigma)

    def _statistics(
        self, candidate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.sigma is not None
        observation = _to_01(self.observation.to(candidate))
        difference = _to_01(candidate) - observation
        normalized = difference / self.sigma.to(candidate)
        local_rms = (
            F.avg_pool2d(
                F.pad(normalized.square(), (self.region_kernel // 2,) * 4, mode="reflect"),
                self.region_kernel,
                stride=1,
            )
            .mean(dim=1, keepdim=True)
            .clamp_min(1e-08)
            .sqrt()
        )
        violation = F.relu(local_rms - self.radius_multiplier)
        return (difference, local_rms, violation)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        self._ensure_nuisance(candidate)
        observation = _to_01(self.observation.to(candidate))
        difference, local_rms, _ = self._statistics(candidate)
        scale = (self.radius_multiplier / local_rms.clamp_min(1e-08)).clamp(max=1.0)
        projected = observation + difference * scale
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        self._ensure_nuisance(candidate)
        difference, local_rms, violation = self._statistics(candidate)
        score = _charbonnier(violation).mean()
        residual = violation.reshape(-1) / math.sqrt(max(violation.numel(), 1))
        assert self.sigma is not None
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "noise_ball_violation": violation.mean(),
                "normalized_residual_rms": local_rms.mean(),
                "estimated_sigma_mean": self.sigma.to(score).mean(),
                "raw_candidate_input_l1": difference.abs().mean(),
            },
        )


class HazeScatteringLikelihoodProjector(_CachedProjector):
    """Atmospheric-scattering re-degradation with fixed online t and A."""

    name = "haze_scattering_redegradation_projection"

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        projection_iterations: int = 4,
        projection_strength: float = 4.0,
        nuisance_grid_long_side: int = 16,
        minimum_transmission: float = 0.05,
    ) -> None:
        super().__init__(observation, output_size)
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Haze scattering consistency requires equal geometry")
        self.projection_iterations = int(projection_iterations)
        self.projection_strength = float(projection_strength)
        self.nuisance_grid_long_side = int(nuisance_grid_long_side)
        self.minimum_transmission = float(minimum_transmission)
        self.airlight: torch.Tensor | None = None
        self.transmission: torch.Tensor | None = None

    def _estimate_nuisance(self, native_endpoint: torch.Tensor) -> None:
        observation = _to_01(self.observation.to(native_endpoint))
        native = _to_01(native_endpoint)
        luminance = _luminance(observation).flatten(2)
        top_count = max(1, math.ceil(luminance.shape[-1] * 0.001))
        top_indices = luminance.topk(top_count, dim=-1).indices
        flattened = observation.flatten(2)
        gathered = torch.gather(flattened, 2, top_indices.expand(-1, flattened.shape[1], -1))
        self.airlight = gathered.mean(dim=-1, keepdim=True).unsqueeze(-1).detach()
        numerator = ((observation - self.airlight) * (native - self.airlight)).sum(
            dim=1, keepdim=True
        )
        denominator = (native - self.airlight).square().sum(dim=1, keepdim=True).clamp_min(0.0001)
        transmission = (numerator / denominator).clamp(self.minimum_transmission, 1.0)
        self.transmission = _smooth_to_grid(transmission, self.nuisance_grid_long_side).detach()

    def _forward(self, candidate_01: torch.Tensor) -> torch.Tensor:
        assert self.airlight is not None and self.transmission is not None
        transmission = self.transmission.to(candidate_01)
        airlight = self.airlight.to(candidate_01)
        return transmission * candidate_01 + (1.0 - transmission) * airlight

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        self._ensure_nuisance(candidate)
        observation = _to_01(self.observation.to(candidate))
        projected = _to_01(candidate)
        assert self.transmission is not None
        transmission = self.transmission.to(projected)
        for _ in range(self.projection_iterations):
            residual = observation - self._forward(projected)
            projected = (
                projected
                + self.projection_strength
                * transmission
                * residual
                / (1.0 + self.projection_strength * transmission.square())
            ).clamp(0.0, 1.0)
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        self._ensure_nuisance(candidate)
        difference = self._forward(_to_01(candidate)) - _to_01(self.observation.to(candidate))
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / math.sqrt(max(difference.numel(), 1))
        assert self.airlight is not None and self.transmission is not None
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "haze_redegradation_l1": difference.abs().mean(),
                "transmission_mean": self.transmission.to(score).mean(),
                "airlight_mean": self.airlight.to(score).mean(),
            },
        )


class HardObservablePyramidProjector:
    """Generic hard projection onto an input-derived observable pyramid.

    A task supplies a coordinate-preserving clean-domain anchor through
    ``_build_anchor_01``.  The generic projector replaces the candidate's
    observable low/mid-frequency component with the anchor and retains only a
    controlled high-frequency residual from the Flow endpoint.  Projecting
    again after a dense warp keeps the final RGB target inside the same global
    feasible set.
    """

    name = "hard_input_anchored_observable_pyramid_projection"
    operator_is_proxy = True
    operator_is_learned = False
    enforce_after_local_warp = True

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        observable_factor: int = 2,
        detail_strength: float = 1.0,
        projection_iterations: int = 8,
        adaptive_hard_transport: bool = False,
        hard_transport_start_fraction: float = 0.65,
        hard_transport_score_threshold: float = 1.0,
        hard_transport_minimum_relative_gain: float = 0.5,
    ) -> None:
        self.observation = observation.detach().clone().float()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("hard pyramid projection requires equal geometry")
        if int(observable_factor) <= 1:
            raise ValueError("observable_factor must be greater than one")
        if not 0.0 <= float(detail_strength) <= 1.0:
            raise ValueError("detail_strength must be in [0, 1]")
        if int(projection_iterations) <= 0:
            raise ValueError("projection_iterations must be positive")
        if not 0.0 <= float(hard_transport_start_fraction) <= 1.0:
            raise ValueError("hard_transport_start_fraction must be in [0, 1]")
        if float(hard_transport_score_threshold) < 0.0:
            raise ValueError("hard_transport_score_threshold must be non-negative")
        if not 0.0 <= float(hard_transport_minimum_relative_gain) <= 1.0:
            raise ValueError("hard_transport_minimum_relative_gain must be in [0, 1]")
        self.observable_factor = int(observable_factor)
        self.detail_strength = float(detail_strength)
        self.projection_iterations = int(projection_iterations)
        self.adaptive_hard_transport = bool(adaptive_hard_transport)
        self.hard_transport_start_fraction = float(hard_transport_start_fraction)
        self.hard_transport_score_threshold = float(hard_transport_score_threshold)
        self.hard_transport_minimum_relative_gain = float(hard_transport_minimum_relative_gain)
        self._anchor_01: torch.Tensor | None = None

    def adaptive_transport_endpoint_scales(
        self,
        step_one_based: int,
        num_steps: int,
        current_score: float,
        full_realization_score: float,
    ) -> tuple[float, ...]:
        """Offer strong endpoint scales only for validated severe late drift.

        The callback still decodes and scores every returned scale before it is
        accepted.  This method merely permits candidates that are larger than
        the native-step trust cap; it never injects an unvalidated correction.
        """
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

    def _build_anchor_01(self, observation_01: torch.Tensor) -> torch.Tensor:
        return observation_01

    def set_native_reference(self, native_endpoint: torch.Tensor) -> None:
        if self._anchor_01 is not None:
            return
        with torch.inference_mode(False), torch.no_grad():
            observation = _to_01(self.observation.to(native_endpoint))
            self._anchor_01 = self._build_anchor_01(observation).detach().clone()

    def _ensure_anchor(self, candidate: torch.Tensor) -> None:
        if self._anchor_01 is None:
            self.set_native_reference(candidate)

    def _down(self, value_01: torch.Tensor) -> torch.Tensor:
        height, width = value_01.shape[-2:]
        return F.interpolate(
            value_01,
            size=(
                max(2, height // self.observable_factor),
                max(2, width // self.observable_factor),
            ),
            mode="area",
        )

    @staticmethod
    def _lift(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(value, size=size, mode="bilinear", align_corners=False)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        self._ensure_anchor(candidate)
        assert self._anchor_01 is not None
        candidate_01 = _to_01(candidate)
        anchor_01 = self._anchor_01.to(candidate_01)
        anchor_observable = self._down(anchor_01)
        candidate_observable = self._down(candidate_01)
        lifted_candidate = self._lift(candidate_observable, tuple(candidate_01.shape[-2:]))
        detail = candidate_01 - lifted_candidate
        projected = (
            self._lift(anchor_observable, tuple(candidate_01.shape[-2:]))
            + self.detail_strength * detail
        ).clamp(0.0, 1.0)
        for _ in range(self.projection_iterations):
            residual = anchor_observable - self._down(projected)
            projected = (projected + self._lift(residual, tuple(projected.shape[-2:]))).clamp(
                0.0, 1.0
            )
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        self._ensure_anchor(candidate)
        assert self._anchor_01 is not None
        candidate_observable = self._down(_to_01(candidate))
        anchor_observable = self._down(self._anchor_01.to(candidate_observable))
        difference = candidate_observable - anchor_observable
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / math.sqrt(max(difference.numel(), 1))
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "hard_observable_pixel_l1": difference.abs().mean(),
                "observable_factor": score.new_tensor(self.observable_factor),
                "detail_strength": score.new_tensor(self.detail_strength),
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)


class LowLightInputAnchoredHardPyramidProjector(HardObservablePyramidProjector):
    """Coordinate-preserving input-only exposure anchor for Low-light.

    A robust global linear-light gain removes the known photometric nuisance
    without consulting the Flow endpoint.  The shared pyramid projector then
    anchors only the observable low/mid-frequency frame, leaving Qwen's
    high-frequency restoration residual untouched.
    """

    name = "lowlight_input_anchored_hard_observable_pyramid_projection"

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        observable_factor: int = 4,
        detail_strength: float = 1.0,
        projection_iterations: int = 8,
        adaptive_hard_transport: bool = False,
        target_luminance_quantile: float = 0.8,
        maximum_linear_gain: float = 8.0,
    ) -> None:
        super().__init__(
            observation=observation,
            output_size=output_size,
            observable_factor=observable_factor,
            detail_strength=detail_strength,
            projection_iterations=projection_iterations,
            adaptive_hard_transport=adaptive_hard_transport,
        )
        self.target_luminance_quantile = float(target_luminance_quantile)
        self.maximum_linear_gain = float(maximum_linear_gain)
        self.exposure_gain: torch.Tensor | None = None

    def _build_anchor_01(self, observation_01: torch.Tensor) -> torch.Tensor:
        linear = observation_01.clamp_min(0.0).pow(2.2)
        luminance = _luminance(linear).flatten(1)
        high = torch.quantile(luminance, 0.9, dim=1).view(-1, 1, 1, 1)
        gain = (self.target_luminance_quantile / high.clamp_min(0.0001)).clamp(
            1.0, self.maximum_linear_gain
        )
        self.exposure_gain = gain.detach().clone()
        return (linear * gain).clamp(0.0, 1.0).pow(1.0 / 2.2)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        result = super().__call__(candidate)
        assert self.exposure_gain is not None
        return CompatibilityResult(
            score=result.score,
            residual=result.residual,
            terms={
                **result.terms,
                "input_only_linear_exposure_gain": self.exposure_gain.to(result.score).mean(),
            },
        )


class HazeInputAnchoredHardPyramidProjector(HardObservablePyramidProjector):
    """HAZE anchor implementation for the generic hard pyramid projector.

    The clean-domain anchor is computed only from the degraded observation by
    dark-channel atmospheric estimation and guided transmission refinement.
    It cannot adapt its nuisance variables to a hallucinated Qwen endpoint.
    """

    name = "haze_input_anchored_hard_observable_pyramid_projection"

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        observable_factor: int = 2,
        detail_strength: float = 1.0,
        projection_iterations: int = 8,
        adaptive_hard_transport: bool = False,
    ) -> None:
        super().__init__(
            observation=observation,
            output_size=output_size,
            observable_factor=observable_factor,
            detail_strength=detail_strength,
            projection_iterations=projection_iterations,
            adaptive_hard_transport=adaptive_hard_transport,
        )
        self.transmission: torch.Tensor | None = None
        self.airlight: torch.Tensor | None = None

    def _build_anchor_01(self, observation_01: torch.Tensor) -> torch.Tensor:
        anchor, transmission, airlight = _dark_channel_dehaze_anchor(observation_01)
        self.transmission = transmission.detach().clone()
        self.airlight = airlight.detach().clone()
        return anchor

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        result = super().__call__(candidate)
        assert self.transmission is not None and self.airlight is not None
        return CompatibilityResult(
            score=result.score,
            residual=result.residual,
            terms={
                **result.terms,
                "input_only_transmission_mean": self.transmission.to(result.score).mean(),
                "input_only_airlight_mean": self.airlight.to(result.score).mean(),
            },
        )


class LowLightReExposureProjector(_CachedProjector):
    """Re-exposure consistency with a smooth gain field and global WB."""

    name = "lowlight_reexposure_likelihood_projection"

    def __init__(
        self,
        observation: torch.Tensor,
        output_size: tuple[int, int],
        projection_iterations: int = 4,
        projection_strength: float = 4.0,
        nuisance_grid_long_side: int = 16,
        epsilon: float = 0.01,
    ) -> None:
        super().__init__(observation, output_size)
        if tuple(self.observation.shape[-2:]) != (self.output_size[1], self.output_size[0]):
            raise ValueError("Low-light re-exposure requires equal geometry")
        self.projection_iterations = int(projection_iterations)
        self.projection_strength = float(projection_strength)
        self.nuisance_grid_long_side = int(nuisance_grid_long_side)
        self.epsilon = float(epsilon)
        self.gain: torch.Tensor | None = None

    def _estimate_nuisance(self, native_endpoint: torch.Tensor) -> None:
        observation = _to_01(self.observation.to(native_endpoint))
        native = _to_01(native_endpoint)
        log_ratio = (
            torch.log(_luminance(observation) + self.epsilon)
            - torch.log(_luminance(native) + self.epsilon)
        ).clamp(-6.0, 1.0)
        illumination_gain = _smooth_to_grid(log_ratio, self.nuisance_grid_long_side).exp()
        base_prediction = native * illumination_gain
        channel_ratio = observation / base_prediction.clamp_min(self.epsilon)
        channel_gain = channel_ratio.flatten(2).median(dim=-1).values
        channel_gain = channel_gain.clamp(0.5, 2.0).unsqueeze(-1).unsqueeze(-1)
        self.gain = (illumination_gain * channel_gain).clamp(0.01, 2.0).detach()

    def _forward(self, candidate_01: torch.Tensor) -> torch.Tensor:
        assert self.gain is not None
        return (self.gain.to(candidate_01) * candidate_01).clamp(0.0, 1.0)

    @torch.no_grad()
    def project_endpoint(self, candidate: torch.Tensor) -> torch.Tensor:
        self._ensure_nuisance(candidate)
        observation = _to_01(self.observation.to(candidate))
        projected = _to_01(candidate)
        assert self.gain is not None
        gain = self.gain.to(projected)
        for _ in range(self.projection_iterations):
            residual = observation - self._forward(projected)
            projected = (
                projected
                + self.projection_strength
                * gain
                * residual
                / (1.0 + self.projection_strength * gain.square())
            ).clamp(0.0, 1.0)
        return _to_neg1(projected)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        self._ensure_nuisance(candidate)
        difference = self._forward(_to_01(candidate)) - _to_01(self.observation.to(candidate))
        score = _charbonnier(difference).mean()
        residual = difference.reshape(-1) / math.sqrt(max(difference.numel(), 1))
        assert self.gain is not None
        return CompatibilityResult(
            score=score,
            residual=residual,
            terms={
                "reexposure_l1": difference.abs().mean(),
                "estimated_exposure_gain_mean": self.gain.to(score).mean(),
                "estimated_exposure_gain_min": self.gain.to(score).min(),
                "estimated_exposure_gain_max": self.gain.to(score).max(),
            },
        )
