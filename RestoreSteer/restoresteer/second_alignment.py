from __future__ import annotations

import torch

from .coherent_edge_realization_guard import coherent_edge_certificates
from .color import _rgb_to_ycbcr
from .filters import (
    _gaussian_lowpass,
    _gradient_energy,
    _spatial_median,
    _structure_tensor_coherence,
)
from .ownership import target_residual_response_certificates


def _weighted_highpass_rms(
    value: torch.Tensor, flat_weight: torch.Tensor, *, gaussian_kernel: int, gaussian_sigma: float
) -> torch.Tensor:
    highpass = value - _gaussian_lowpass(value, gaussian_kernel, gaussian_sigma)
    energy = flat_weight * highpass.square().mean(dim=1, keepdim=True)
    return (energy.sum() / flat_weight.sum().clamp_min(1e-08)).clamp_min(0.0).sqrt()


@torch.no_grad()
def dynamic_second_structure_certificate(
    nominal: torch.Tensor,
    structure_target: torch.Tensor,
    *,
    gaussian_kernel: int = 9,
    gaussian_sigma: float = 2.0,
    statistics_kernel: int = 9,
    artifact_minimum_excess_rms: float = 0.004,
    artifact_minimum_reduction_ratio: float = 0.1,
    artifact_minimum_edge_retention: float = 0.6,
    artifact_coherent_edge_threshold: float = 0.65,
    geometry_maximum_phase: float = 0.8,
    geometry_minimum_support_fraction: float = 0.02,
) -> tuple[dict[str, float | bool | str], dict[str, torch.Tensor]]:
    """Certify whether the second alignment nominal endpoint needs structure control.

    Artifact evidence is target-relative: high-frequency energy must be
    present in the nominal endpoint and reduced by the independently optimized
    structure target.  The soft flat mask is derived from the union of their
    low-pass luminance structure, preventing genuine edges in either image
    from certifying themselves as noise.

    Geometry evidence uses signed edge phase rather than edge magnitude.  A
    target that only softens an already aligned edge therefore does not trigger
    a second structure transaction.
    """
    if nominal.shape != structure_target.shape or nominal.ndim != 4 or nominal.shape[1] != 3:
        raise ValueError("nominal and structure target must be matching BCHW RGB tensors")
    if gaussian_kernel < 3 or gaussian_kernel % 2 == 0:
        raise ValueError("gaussian_kernel must be odd and at least three")
    if gaussian_sigma <= 0.0:
        raise ValueError("gaussian_sigma must be positive")
    if statistics_kernel < 3 or statistics_kernel % 2 == 0:
        raise ValueError("statistics_kernel must be odd and at least three")
    if artifact_minimum_excess_rms < 0.0:
        raise ValueError("artifact minimum excess RMS must be nonnegative")
    if not 0.0 <= artifact_minimum_reduction_ratio <= 1.0:
        raise ValueError("artifact minimum reduction ratio must lie in [0,1]")
    if artifact_minimum_edge_retention < 0.0:
        raise ValueError("artifact minimum edge retention must be nonnegative")
    if not 0.0 <= artifact_coherent_edge_threshold <= 1.0:
        raise ValueError("artifact coherent-edge threshold must lie in [0,1]")
    if not -1.0 <= geometry_maximum_phase <= 1.0:
        raise ValueError("geometry maximum phase must lie in [-1,1]")
    if not 0.0 <= geometry_minimum_support_fraction <= 1.0:
        raise ValueError("geometry minimum support fraction must lie in [0,1]")
    nominal_y, nominal_c = _rgb_to_ycbcr(nominal.float())
    target_y, target_c = _rgb_to_ycbcr(structure_target.float())
    nominal_y_low = _gaussian_lowpass(nominal_y, gaussian_kernel, gaussian_sigma)
    target_y_low = _gaussian_lowpass(target_y, gaussian_kernel, gaussian_sigma)
    structure = torch.maximum(
        _gradient_energy(nominal_y_low, statistics_kernel),
        _gradient_energy(target_y_low, statistics_kernel),
    )
    structure_floor = _spatial_median(structure).clamp_min(1e-08)
    flat_weight = structure_floor / (structure + structure_floor)
    nominal_luma_rms = _weighted_highpass_rms(
        nominal_y, flat_weight, gaussian_kernel=gaussian_kernel, gaussian_sigma=gaussian_sigma
    )
    target_luma_rms = _weighted_highpass_rms(
        target_y, flat_weight, gaussian_kernel=gaussian_kernel, gaussian_sigma=gaussian_sigma
    )
    nominal_chroma_rms = _weighted_highpass_rms(
        nominal_c, flat_weight, gaussian_kernel=gaussian_kernel, gaussian_sigma=gaussian_sigma
    )
    target_chroma_rms = _weighted_highpass_rms(
        target_c, flat_weight, gaussian_kernel=gaussian_kernel, gaussian_sigma=gaussian_sigma
    )
    luma_excess = (nominal_luma_rms - target_luma_rms).clamp_min(0.0)
    chroma_excess = (nominal_chroma_rms - target_chroma_rms).clamp_min(0.0)
    luma_reduction = luma_excess / nominal_luma_rms.clamp_min(1e-08)
    chroma_reduction = chroma_excess / nominal_chroma_rms.clamp_min(1e-08)
    removable_high_frequency = bool(
        (
            luma_excess >= artifact_minimum_excess_rms
            and luma_reduction >= artifact_minimum_reduction_ratio
        ).item()
        or (
            chroma_excess >= artifact_minimum_excess_rms
            and chroma_reduction >= artifact_minimum_reduction_ratio
        ).item()
    )
    edge = coherent_edge_certificates(
        nominal,
        structure_target,
        analysis_sigma=max(0.5, gaussian_sigma * 0.6),
        support_quantile=0.75,
        ring_radius=max(1, statistics_kernel // 3),
    )
    structure_weight = 1.0 - flat_weight
    nominal_edge_coherence = (
        structure_weight * _structure_tensor_coherence(nominal_y_low, statistics_kernel)
    ).sum() / structure_weight.sum().clamp_min(1e-08)
    artifact_required = bool(
        removable_high_frequency
        and (
            float(nominal_edge_coherence.item()) < artifact_coherent_edge_threshold
            or edge["coherent_edge_retention"] >= artifact_minimum_edge_retention
        )
    )
    geometry_required = bool(
        edge["coherent_edge_support_fraction"] >= geometry_minimum_support_fraction
        and edge["coherent_edge_phase"] <= geometry_maximum_phase
    )
    required = bool(artifact_required or geometry_required)
    if artifact_required and geometry_required:
        reason = "artifact_and_structure_mismatch"
    elif artifact_required:
        reason = "removable_flat_region_artifact"
    elif geometry_required:
        reason = "signed_edge_phase_mismatch"
    else:
        reason = "nominal_structure_already_consistent"
    diagnostics: dict[str, float | bool | str] = {
        "required": required,
        "artifact_required": artifact_required,
        "removable_high_frequency": removable_high_frequency,
        "geometry_required": geometry_required,
        "reason": reason,
        "nominal_flat_luma_highpass_rms": float(nominal_luma_rms.item()),
        "target_flat_luma_highpass_rms": float(target_luma_rms.item()),
        "flat_luma_excess_rms": float(luma_excess.item()),
        "flat_luma_reduction_ratio": float(luma_reduction.item()),
        "nominal_flat_chroma_highpass_rms": float(nominal_chroma_rms.item()),
        "target_flat_chroma_highpass_rms": float(target_chroma_rms.item()),
        "flat_chroma_excess_rms": float(chroma_excess.item()),
        "flat_chroma_reduction_ratio": float(chroma_reduction.item()),
        "edge_phase": float(edge["coherent_edge_phase"]),
        "edge_retention": float(edge["coherent_edge_retention"]),
        "edge_spread_ratio": float(edge["coherent_edge_spread_ratio"]),
        "edge_support_fraction": float(edge["coherent_edge_support_fraction"]),
        "nominal_edge_coherence": float(nominal_edge_coherence.item()),
    }
    debug = {
        "same_noise_dynamic_second_structure_flat_weight": flat_weight.expand(-1, 3, -1, -1) * 2.0
        - 1.0,
        "same_noise_dynamic_second_structure_artifact": (
            flat_weight * (nominal_y - nominal_y_low - (target_y - target_y_low)).abs()
        )
        .expand(-1, 3, -1, -1)
        .clamp(0.0, 0.25)
        * 8.0
        - 1.0,
    }
    return (diagnostics, debug)


@torch.no_grad()
def dynamic_second_structure_transaction_certificate(
    nominal: torch.Tensor,
    structure_target: torch.Tensor,
    candidate: torch.Tensor,
    *,
    trigger: dict[str, float | bool | str],
    gaussian_kernel: int = 9,
    gaussian_sigma: float = 2.0,
    statistics_kernel: int = 9,
    artifact_minimum_excess_rms: float = 0.004,
    artifact_minimum_reduction_ratio: float = 0.1,
    artifact_minimum_edge_retention: float = 0.95,
    artifact_coherent_edge_threshold: float = 0.65,
    artifact_maximum_edge_spread_ratio: float = 1.5,
    artifact_nonregression_required: bool = False,
    artifact_maximum_increase_rms: float = 0.004,
    geometry_minimum_target_reduction_ratio: float = 0.05,
    geometry_minimum_phase_gain: float = 0.01,
    geometry_sufficient_phase: float = 0.9,
    minimum_response_cosine: float = 0.2,
    maximum_orthogonal_ratio: float = 0.95,
) -> dict[str, float | bool | str]:
    """Certify the complete second alignment transaction before mutating live state."""
    if not nominal.shape == structure_target.shape == candidate.shape:
        raise ValueError("transaction images must have matching shapes")
    if artifact_minimum_excess_rms < 0.0:
        raise ValueError("artifact minimum excess RMS must be nonnegative")
    if not 0.0 <= artifact_minimum_reduction_ratio <= 1.0:
        raise ValueError("artifact minimum reduction ratio must lie in [0,1]")
    if artifact_minimum_edge_retention < 0.0:
        raise ValueError("artifact minimum edge retention must be nonnegative")
    if not 0.0 <= artifact_coherent_edge_threshold <= 1.0:
        raise ValueError("artifact coherent-edge threshold must lie in [0,1]")
    if artifact_maximum_edge_spread_ratio < 1.0:
        raise ValueError("artifact maximum edge spread ratio must be at least one")
    if artifact_maximum_increase_rms < 0.0:
        raise ValueError("artifact maximum increase RMS must be nonnegative")
    if not 0.0 <= geometry_minimum_target_reduction_ratio <= 1.0:
        raise ValueError("geometry target reduction ratio must lie in [0,1]")
    if geometry_minimum_phase_gain < 0.0:
        raise ValueError("geometry minimum phase gain must be nonnegative")
    if not -1.0 <= geometry_sufficient_phase <= 1.0:
        raise ValueError("geometry sufficient phase must lie in [-1,1]")
    if not -1.0 <= minimum_response_cosine <= 1.0:
        raise ValueError("minimum response cosine must lie in [-1,1]")
    if not 0.0 <= maximum_orthogonal_ratio <= 1.0:
        raise ValueError("maximum orthogonal ratio must lie in [0,1]")
    candidate_gate, _ = dynamic_second_structure_certificate(
        candidate,
        structure_target,
        gaussian_kernel=gaussian_kernel,
        gaussian_sigma=gaussian_sigma,
        statistics_kernel=statistics_kernel,
        artifact_minimum_excess_rms=artifact_minimum_excess_rms,
        artifact_minimum_reduction_ratio=artifact_minimum_reduction_ratio,
    )
    nominal_to_candidate = coherent_edge_certificates(
        nominal,
        candidate,
        analysis_sigma=max(0.5, gaussian_sigma * 0.6),
        support_quantile=0.75,
        ring_radius=max(1, statistics_kernel // 3),
    )
    target_to_nominal = coherent_edge_certificates(
        structure_target,
        nominal,
        analysis_sigma=max(0.5, gaussian_sigma * 0.6),
        support_quantile=0.75,
        ring_radius=max(1, statistics_kernel // 3),
    )
    target_to_candidate = coherent_edge_certificates(
        structure_target,
        candidate,
        analysis_sigma=max(0.5, gaussian_sigma * 0.6),
        support_quantile=0.75,
        ring_radius=max(1, statistics_kernel // 3),
    )
    response = target_residual_response_certificates(structure_target, nominal, candidate)
    baseline_target_rms = float(
        (nominal.float() - structure_target.float()).square().mean().clamp_min(0.0).sqrt().item()
    )
    target_reduction_ratio = max(
        0.0, baseline_target_rms - float(response["target_residual_rms"])
    ) / max(baseline_target_rms, 1e-08)
    baseline_artifact = max(
        float(trigger.get("flat_luma_excess_rms", 0.0)),
        float(trigger.get("flat_chroma_excess_rms", 0.0)),
    )
    candidate_artifact = max(
        float(candidate_gate["flat_luma_excess_rms"]),
        float(candidate_gate["flat_chroma_excess_rms"]),
    )
    artifact_reduction_ratio = max(0.0, baseline_artifact - candidate_artifact) / max(
        baseline_artifact, 1e-08
    )
    artifact_increase_rms = max(0.0, candidate_artifact - baseline_artifact)
    artifact_nonregression_safe = bool(
        not artifact_nonregression_required
        or artifact_increase_rms <= artifact_maximum_increase_rms
    )
    coherent_native_structure = bool(
        float(trigger.get("nominal_edge_coherence", 1.0)) >= artifact_coherent_edge_threshold
    )
    native_edges_safe = bool(
        not coherent_native_structure
        or (
            nominal_to_candidate["coherent_edge_retention"] >= artifact_minimum_edge_retention
            and nominal_to_candidate["coherent_edge_phase"] >= geometry_sufficient_phase
            and (
                nominal_to_candidate["coherent_edge_spread_ratio"]
                <= artifact_maximum_edge_spread_ratio
            )
        )
    )
    artifact_progress = bool(
        not bool(trigger.get("artifact_required", False))
        or (artifact_reduction_ratio >= artifact_minimum_reduction_ratio and native_edges_safe)
    )
    phase_gain = float(target_to_candidate["coherent_edge_phase"]) - float(
        target_to_nominal["coherent_edge_phase"]
    )
    geometry_progress = bool(
        not bool(trigger.get("geometry_required", False))
        or (
            target_reduction_ratio >= geometry_minimum_target_reduction_ratio
            and (
                phase_gain >= geometry_minimum_phase_gain
                or target_to_candidate["coherent_edge_phase"] >= geometry_sufficient_phase
            )
        )
    )
    response_safe = bool(
        response["target_response_cosine"] >= minimum_response_cosine
        and response["orthogonal_response_ratio"] <= maximum_orthogonal_ratio
    )
    accepted = bool(
        artifact_nonregression_safe and artifact_progress and geometry_progress and response_safe
    )
    if not artifact_nonregression_safe:
        reason = "introduced_artifact_regression"
    elif not artifact_progress:
        reason = "artifact_progress_or_edge_preservation_failed"
    elif not geometry_progress:
        reason = "structure_target_progress_failed"
    elif not response_safe:
        reason = "off_target_frozen_model_response"
    else:
        reason = "trigger_specific_progress_certified"
    return {
        "accepted": accepted,
        "reason": reason,
        "artifact_progress": artifact_progress,
        "artifact_nonregression_required": bool(artifact_nonregression_required),
        "artifact_nonregression_safe": artifact_nonregression_safe,
        "artifact_maximum_increase_rms": float(artifact_maximum_increase_rms),
        "artifact_increase_rms": artifact_increase_rms,
        "native_edges_safe": native_edges_safe,
        "geometry_progress": geometry_progress,
        "response_safe": response_safe,
        "baseline_artifact_rms": baseline_artifact,
        "candidate_artifact_rms": candidate_artifact,
        "artifact_reduction_ratio": artifact_reduction_ratio,
        "native_edge_retention": float(nominal_to_candidate["coherent_edge_retention"]),
        "native_edge_phase": float(nominal_to_candidate["coherent_edge_phase"]),
        "native_edge_spread_ratio": float(nominal_to_candidate["coherent_edge_spread_ratio"]),
        "baseline_target_rms": baseline_target_rms,
        "candidate_target_rms": float(response["target_residual_rms"]),
        "target_reduction_ratio": target_reduction_ratio,
        "target_phase_before": float(target_to_nominal["coherent_edge_phase"]),
        "target_phase_after": float(target_to_candidate["coherent_edge_phase"]),
        "target_phase_gain": phase_gain,
        "target_response_cosine": float(response["target_response_cosine"]),
        "orthogonal_response_ratio": float(response["orthogonal_response_ratio"]),
    }
