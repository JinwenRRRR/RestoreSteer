from __future__ import annotations

import torch

from .flow_prior import tensor_rms


def bounded_realization_error_cancellation(
    realization_error: torch.Tensor, *, maximum_rms: float
) -> torch.Tensor:
    """Return ``-error`` with only a global endpoint-RMS trust region."""
    if maximum_rms <= 0.0:
        raise ValueError("maximum RMS must be positive")
    correction = -realization_error.detach().float()
    rms = float(tensor_rms(correction).item())
    if rms > maximum_rms:
        correction = correction * (maximum_rms / max(rms, 1e-12))
    return correction


def trajectory_only_response_certificate(
    baseline_endpoint: torch.Tensor,
    desired_correction: torch.Tensor,
    realized_endpoint: torch.Tensor,
) -> dict[str, float]:
    """Measure whether a probe realizes the requested cancellation.

    All three tensors are internal clean endpoints at the same diffusion
    time.  No image observation, task label, degradation model, or target RGB
    enters this certificate.
    """
    if baseline_endpoint.shape != desired_correction.shape:
        raise ValueError("baseline endpoint and desired correction shapes differ")
    if realized_endpoint.shape != baseline_endpoint.shape:
        raise ValueError("realized and baseline endpoint shapes differ")
    baseline = baseline_endpoint.detach().float()
    desired = desired_correction.detach().float()
    response = realized_endpoint.detach().float() - baseline
    target = baseline + desired
    desired_energy = desired.square().sum().clamp_min(1e-12)
    response_rms = float(tensor_rms(response).item())
    desired_rms = float(tensor_rms(desired).item())
    baseline_target_rms = desired_rms
    realized_target_rms = float(tensor_rms(realized_endpoint.float() - target).item())
    cosine = float(
        (
            (response * desired).sum()
            / (response.square().sum().sqrt() * desired_energy.sqrt()).clamp_min(1e-12)
        ).item()
    )
    projection = (response * desired).sum() / desired_energy * desired
    orthogonal_ratio = float(tensor_rms(response - projection).item()) / max(response_rms, 1e-12)
    return {
        "desired_correction_rms": desired_rms,
        "response_rms": response_rms,
        "baseline_target_rms": baseline_target_rms,
        "realized_target_rms": realized_target_rms,
        "target_reduction": baseline_target_rms - realized_target_rms,
        "response_cosine": cosine,
        "orthogonal_response_ratio": orthogonal_ratio,
    }


def trajectory_only_response_is_safe(
    certificate: dict[str, float],
    *,
    minimum_target_reduction: float,
    minimum_response_cosine: float,
    maximum_orthogonal_ratio: float,
) -> bool:
    """Accept only a directionally faithful reduction of measured error."""
    return bool(
        certificate["target_reduction"] >= minimum_target_reduction
        and certificate["response_cosine"] >= minimum_response_cosine
        and (certificate["orthogonal_response_ratio"] <= maximum_orthogonal_ratio)
    )
