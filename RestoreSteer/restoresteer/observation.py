from __future__ import annotations

import torch
import torch.nn.functional as F

from .scores import CompatibilityResult


def _to_01(value: torch.Tensor) -> torch.Tensor:
    return ((value.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _safe_odd_kernel(requested: int, height: int, width: int) -> int:
    size = min(int(requested), int(height), int(width))
    if size % 2 == 0:
        size -= 1
    return max(1, size)


def _box_filter_reflect(value: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size == 1:
        return value
    padding = kernel_size // 2
    padded = F.pad(value, (padding, padding, padding, padding), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=kernel_size, stride=1)


def _gaussian_kernel(
    sigma: float, kernel_size: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    axis = torch.arange(kernel_size, device=device, dtype=dtype)
    axis = axis - (kernel_size - 1) / 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


class ForwardObservationLikelihood:
    """One uncertainty-aware likelihood over task forward degradation maps."""

    name = "forward_only_uncertainty_aware_observation_likelihood"
    operator_is_learned = False
    input_rgb_target_free = True
    inverse_operator_used = False
    _ALIASES = {
        "SR": "SUPER_RESOLUTION",
        "SUPER_RESOLUTION": "SUPER_RESOLUTION",
        "BLUR": "BLUR",
        "HAZE": "HAZE",
        "LOWLIGHT": "LOW_LIGHT",
        "LOW_LIGHT": "LOW_LIGHT",
        "NOISE": "NOISE",
        "COLORIZATION": "COLORIZATION",
    }

    def __init__(
        self,
        observation: torch.Tensor,
        task: str,
        output_size: tuple[int, int],
        minimum_sigma: float = 0.01,
        maximum_sigma: float = 0.2,
        pyramid_factors: tuple[int, ...] = (1, 2, 4),
        blur_sigma: float = 2.0,
        blur_kernel_size: int = 11,
        haze_omega: float = 0.95,
        haze_dark_kernel_size: int = 15,
        haze_minimum_transmission: float = 0.2,
        lowlight_illumination_kernel_size: int = 31,
        lowlight_minimum_illumination: float = 0.12,
    ) -> None:
        normalized = str(task).upper().replace("-", "_")
        if normalized not in self._ALIASES:
            raise ValueError(f"unsupported forward-only task: {task}")
        if observation.ndim != 4:
            raise ValueError("observation must be BCHW")
        if not 0 < minimum_sigma <= maximum_sigma:
            raise ValueError("expected 0 < minimum_sigma <= maximum_sigma")
        if not pyramid_factors or any((int(v) < 1 for v in pyramid_factors)):
            raise ValueError("pyramid factors must be positive")
        if blur_sigma <= 0 or blur_kernel_size <= 0 or blur_kernel_size % 2 == 0:
            raise ValueError("blur sigma/kernel must be positive and kernel odd")
        if not 0 < haze_omega <= 1 or not 0 < haze_minimum_transmission <= 1:
            raise ValueError("invalid haze forward-model settings")
        if not 0 < lowlight_minimum_illumination <= 1:
            raise ValueError("invalid low-light illumination floor")
        self.task = self._ALIASES[normalized]
        self.observation = _to_01(observation).cpu()
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.minimum_sigma = float(minimum_sigma)
        self.maximum_sigma = float(maximum_sigma)
        self.pyramid_factors = tuple(sorted(set((int(v) for v in pyramid_factors))))
        self.blur_sigma = float(blur_sigma)
        self.blur_kernel_size = int(blur_kernel_size)
        self.haze_omega = float(haze_omega)
        self.haze_dark_kernel_size = int(haze_dark_kernel_size)
        self.haze_minimum_transmission = float(haze_minimum_transmission)
        self.lowlight_illumination_kernel_size = int(lowlight_illumination_kernel_size)
        self.lowlight_minimum_illumination = float(lowlight_minimum_illumination)
        self.operator_is_proxy = self.task in {"BLUR", "HAZE", "LOW_LIGHT"}
        expected_hw = (self.output_size[1], self.output_size[0])
        if self.task != "SUPER_RESOLUTION" and self.observation.shape[-2:] != expected_hw:
            raise ValueError(
                f"{self.task} requires equal observation/output geometry, got {tuple(self.observation.shape[-2:])} and {expected_hw}"
            )
        self._sigma = self._estimate_input_sigma(self.observation).detach().cpu()
        self._transmission: torch.Tensor | None = None
        self._airlight: torch.Tensor | None = None
        self._illumination: torch.Tensor | None = None
        if self.task == "HAZE":
            transmission, airlight = self._estimate_haze(self.observation)
            self._transmission = transmission.detach().cpu()
            self._airlight = airlight.detach().cpu()
        elif self.task == "LOW_LIGHT":
            self._illumination = self._estimate_illumination(self.observation).detach().cpu()

    def _estimate_input_sigma(self, observation: torch.Tensor) -> torch.Tensor:
        gray = observation.mean(dim=1, keepdim=True)
        high = gray - _box_filter_reflect(gray, 3)
        flat = high.flatten(1)
        median = flat.median(dim=1).values.view(-1, 1, 1, 1)
        mad = (flat - median.flatten(1)).abs().median(dim=1).values
        sigma = (mad / 0.67448975).view(-1, 1, 1, 1)
        return sigma.clamp(self.minimum_sigma, self.maximum_sigma)

    @staticmethod
    def _dark_channel(value: torch.Tensor, kernel_size: int) -> torch.Tensor:
        dark = value.amin(dim=1, keepdim=True)
        if kernel_size == 1:
            return dark
        return -F.max_pool2d(-dark, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def _estimate_haze(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kernel = _safe_odd_kernel(
            self.haze_dark_kernel_size, observation.shape[-2], observation.shape[-1]
        )
        dark = self._dark_channel(observation, kernel)
        flat_dark = dark.flatten(1)
        pixel_count = flat_dark.shape[1]
        top_count = max(1, round(pixel_count * 0.001))
        indices = flat_dark.topk(top_count, dim=1).indices
        pixels = observation.permute(0, 2, 3, 1).reshape(observation.shape[0], pixel_count, 3)
        candidates = pixels.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3))
        brightest = candidates.mean(dim=-1).argmax(dim=1)
        airlight = (
            candidates[torch.arange(candidates.shape[0]), brightest]
            .view(-1, 3, 1, 1)
            .clamp_min(0.05)
        )
        normalized = (observation / airlight).clamp(0.0, 1.0)
        transmission = 1.0 - self.haze_omega * self._dark_channel(normalized, kernel)
        transmission = _box_filter_reflect(transmission, kernel).clamp(
            self.haze_minimum_transmission, 1.0
        )
        return (transmission, airlight)

    def _estimate_illumination(self, observation: torch.Tensor) -> torch.Tensor:
        kernel = _safe_odd_kernel(
            self.lowlight_illumination_kernel_size, observation.shape[-2], observation.shape[-1]
        )
        illumination = observation.amax(dim=1, keepdim=True)
        return _box_filter_reflect(illumination, kernel).clamp(
            self.lowlight_minimum_illumination, 1.0
        )

    def _forward(self, candidate_01: torch.Tensor) -> torch.Tensor:
        observation = self.observation.to(candidate_01)
        if self.task == "SUPER_RESOLUTION":
            return F.adaptive_avg_pool2d(candidate_01, observation.shape[-2:])
        if self.task == "BLUR":
            kernel_size = _safe_odd_kernel(
                self.blur_kernel_size, candidate_01.shape[-2], candidate_01.shape[-1]
            )
            kernel = _gaussian_kernel(
                self.blur_sigma, kernel_size, device=candidate_01.device, dtype=candidate_01.dtype
            ).view(1, 1, kernel_size, kernel_size)
            padded = F.pad(candidate_01, (kernel_size // 2,) * 4, mode="reflect")
            return F.conv2d(
                padded,
                kernel.expand(candidate_01.shape[1], 1, -1, -1),
                groups=candidate_01.shape[1],
            )
        if self.task == "HAZE":
            assert self._transmission is not None and self._airlight is not None
            transmission = self._transmission.to(candidate_01)
            airlight = self._airlight.to(candidate_01)
            return (transmission * candidate_01 + (1.0 - transmission) * airlight).clamp(0.0, 1.0)
        if self.task == "LOW_LIGHT":
            assert self._illumination is not None
            return (self._illumination.to(candidate_01) * candidate_01).clamp(0.0, 1.0)
        if self.task == "COLORIZATION":
            gray = candidate_01.mean(dim=1, keepdim=True)
            return gray.repeat(1, candidate_01.shape[1], 1, 1)
        return candidate_01

    def _residual_terms(
        self, candidate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        candidate_01 = ((candidate.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        prediction = self._forward(candidate_01)
        observation = self.observation.to(prediction)
        sigma = self._sigma.to(prediction)
        residuals: list[torch.Tensor] = []
        losses: list[torch.Tensor] = []
        for factor in self.pyramid_factors:
            if factor == 1:
                predicted_scale = prediction
                observed_scale = observation
            else:
                target_size = (
                    max(1, prediction.shape[-2] // factor),
                    max(1, prediction.shape[-1] // factor),
                )
                predicted_scale = F.adaptive_avg_pool2d(prediction, target_size)
                observed_scale = F.adaptive_avg_pool2d(observation, target_size)
            raw = predicted_scale - observed_scale
            excess = F.relu(raw.abs() - sigma)
            normalized = excess / sigma.clamp_min(1e-06)
            signed = raw.sign() * normalized
            residuals.append(signed.reshape(-1))
            losses.append((torch.sqrt(normalized.square() + 1e-06) - 0.001).mean())
        residual = torch.cat(residuals)
        score = torch.stack(losses).mean()
        raw_l1 = (prediction - observation).abs().mean()
        return (score, residual, raw_l1)

    def __call__(self, candidate: torch.Tensor) -> CompatibilityResult:
        score, residual, raw_l1 = self._residual_terms(candidate)
        return CompatibilityResult(
            score=score,
            residual=residual / max(residual.numel() ** 0.5, 1.0),
            terms={
                "forward_observation_likelihood": score,
                "raw_forward_residual_l1": raw_l1,
                "input_estimated_sigma": self._sigma.to(score).mean(),
                "input_predicted_nuisance": score.new_tensor(
                    float(self.task in {"HAZE", "LOW_LIGHT", "NOISE"})
                ),
                "input_rgb_target_free": score.new_tensor(1.0),
                "inverse_operator_used": score.new_tensor(0.0),
            },
        )

    @torch.no_grad()
    def evaluate(self, candidate: torch.Tensor) -> CompatibilityResult:
        return self(candidate)

    @staticmethod
    def observation_satisfied(score: float) -> bool:
        return float(score) <= 1e-10
