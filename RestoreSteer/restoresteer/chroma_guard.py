from __future__ import annotations

import torch

from .color import _rgb_to_ycbcr
from .filters import _gaussian_lowpass, _gradient_energy, _spatial_median


def select_gain_retained_flat_chroma_candidate(
    candidates: list[dict[str, object]], *, reference_score: float, gain_retention: float
) -> tuple[dict[str, object], float, float]:
    """Select the least noisy whole write that retains enough task gain."""
    if not candidates:
        raise ValueError("candidates must not be empty")
    if not 0.0 < gain_retention <= 1.0:
        raise ValueError("gain_retention must be in (0, 1]")
    for candidate in candidates:
        if "observation_score" not in candidate:
            raise ValueError("every candidate needs observation_score")
        if "flat_chroma_innovation_rms" not in candidate:
            raise ValueError("every candidate needs flat_chroma_innovation_rms")
        if "endpoint_scale" not in candidate:
            raise ValueError("every candidate needs endpoint_scale")
    maximum_gain = max(
        (
            max(reference_score - float(candidate["observation_score"]), 0.0)
            for candidate in candidates
        )
    )
    required_gain = gain_retention * maximum_gain
    admitted = [
        candidate
        for candidate in candidates
        if reference_score - float(candidate["observation_score"]) >= required_gain - 1e-12
    ]
    selected = min(
        admitted,
        key=lambda candidate: (
            float(candidate["flat_chroma_innovation_rms"]),
            float(candidate["observation_score"]),
            -float(candidate["endpoint_scale"]),
        ),
    )
    return (selected, maximum_gain, required_gain)


@torch.no_grad()
def flat_chroma_innovation_certificate(
    native: torch.Tensor,
    candidate: torch.Tensor,
    *,
    gaussian_kernel: int = 9,
    gaussian_sigma: float = 2.0,
    statistics_kernel: int = 9,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Measure unsupported chroma innovation without changing the candidate.

    ``innovation`` is the candidate-minus-native chroma at the same diffusion
    time.  Only its high-pass component is scored, and only where the union of
    native/candidate low-pass luminance structure is weak.  The result is a
    task-independent scalar suitable for selecting among *whole* latent-write
    scales; it is not an actuator and cannot blur the candidate itself.
    """
    if native.shape != candidate.shape or native.ndim != 4 or native.shape[1] != 3:
        raise ValueError("native and candidate must be matching BCHW RGB tensors")
    if gaussian_kernel < 3 or gaussian_kernel % 2 == 0:
        raise ValueError("gaussian_kernel must be odd and at least three")
    if gaussian_sigma <= 0.0:
        raise ValueError("gaussian_sigma must be positive")
    if statistics_kernel < 3 or statistics_kernel % 2 == 0:
        raise ValueError("statistics_kernel must be odd and at least three")
    native_y, native_c = _rgb_to_ycbcr(native)
    candidate_y, candidate_c = _rgb_to_ycbcr(candidate)
    native_y_low = _gaussian_lowpass(native_y, gaussian_kernel, gaussian_sigma)
    candidate_y_low = _gaussian_lowpass(candidate_y, gaussian_kernel, gaussian_sigma)
    structure = torch.maximum(
        _gradient_energy(native_y_low, statistics_kernel),
        _gradient_energy(candidate_y_low, statistics_kernel),
    )
    structure_floor = _spatial_median(structure).clamp_min(1e-08)
    flat_weight = structure_floor / (structure + structure_floor)
    chroma_innovation = candidate_c - native_c
    chroma_innovation_high = chroma_innovation - _gaussian_lowpass(
        chroma_innovation, gaussian_kernel, gaussian_sigma
    )
    weighted_energy = flat_weight * chroma_innovation_high.square().mean(dim=1, keepdim=True)
    flat_chroma_rms = (
        (weighted_energy.sum() / flat_weight.sum().clamp_min(1e-08)).clamp_min(0.0).sqrt()
    )
    total_chroma_rms = chroma_innovation_high.square().mean().clamp_min(0.0).sqrt()
    diagnostics = {
        "flat_chroma_innovation_rms": float(flat_chroma_rms.item()),
        "total_chroma_innovation_rms": float(total_chroma_rms.item()),
        "flat_weight_mean": float(flat_weight.mean().item()),
    }
    debug = {
        "same_noise_flat_chroma_weight": flat_weight.expand(-1, 3, -1, -1) * 2.0 - 1.0,
        "same_noise_flat_chroma_innovation_magnitude": chroma_innovation_high.square()
        .mean(dim=1, keepdim=True)
        .clamp_min(0.0)
        .sqrt()
        .expand(-1, 3, -1, -1)
        .clamp(0.0, 0.25)
        * 8.0
        - 1.0,
    }
    return (diagnostics, debug)
