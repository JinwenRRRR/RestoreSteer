from __future__ import annotations

import torch
import torch.nn.functional as F

from .color import _rgb_to_ycbcr
from .filters import _separable_gaussian_lowpass


def _forward_gradient(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = F.pad(value[..., 1:] - value[..., :-1], (0, 1, 0, 0))
    grad_y = F.pad(value[..., 1:, :] - value[..., :-1, :], (0, 0, 0, 1))
    return (grad_x, grad_y)


@torch.no_grad()
def coherent_edge_certificates(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    analysis_sigma: float = 1.2,
    support_quantile: float = 0.75,
    ring_radius: int = 3,
) -> dict[str, float]:
    """Measure edge survival, signed phase agreement, and duplicate-edge spread.

    The support mask comes only from the clean endpoint proposal. Finest-scale
    energy outside that mask therefore cannot make noise certify itself as
    detail. No task name, degraded observation, or degradation score is used.
    """
    if reference.shape != candidate.shape or reference.ndim != 4:
        raise ValueError("reference and candidate must be matching BCHW tensors")
    if analysis_sigma <= 0.0 or not 0.0 < support_quantile < 1.0:
        raise ValueError("invalid coherent-edge analysis settings")
    if ring_radius < 1:
        raise ValueError("ring_radius must be positive")
    reference_y, _ = _rgb_to_ycbcr(reference.float())
    candidate_y, _ = _rgb_to_ycbcr(candidate.float())
    reference_y = _separable_gaussian_lowpass(reference_y, analysis_sigma)
    candidate_y = _separable_gaussian_lowpass(candidate_y, analysis_sigma)
    ref_x, ref_y = _forward_gradient(reference_y)
    cand_x, cand_y = _forward_gradient(candidate_y)
    ref_magnitude = (ref_x.square() + ref_y.square() + 1e-10).sqrt()
    cand_magnitude = (cand_x.square() + cand_y.square() + 1e-10).sqrt()
    threshold = torch.quantile(
        ref_magnitude.flatten(2), support_quantile, dim=2, keepdim=True
    ).unsqueeze(-1)
    support = ((ref_magnitude - threshold) / (threshold + 1e-08)).clamp(0.0, 1.0)
    support_mass = support.sum()
    if float(support_mass.item()) < 1.0:
        return {
            "coherent_edge_retention": 1.0,
            "coherent_edge_phase": 1.0,
            "coherent_edge_spread_ratio": 1.0,
            "coherent_edge_support_fraction": 0.0,
        }
    reference_energy = (support * ref_magnitude).sum().clamp_min(1e-08)
    candidate_energy = (support * cand_magnitude).sum()
    retention = candidate_energy / reference_energy
    signed_alignment = (cand_x * ref_x + cand_y * ref_y) / (cand_magnitude * ref_magnitude + 1e-08)
    phase = (support * signed_alignment).sum() / support_mass
    core = (support >= 0.25).to(support)
    kernel = 2 * int(ring_radius) + 1
    dilated = F.max_pool2d(core, kernel_size=kernel, stride=1, padding=ring_radius)
    ring = (dilated - core).clamp(0.0, 1.0)

    def ring_to_core(magnitude: torch.Tensor) -> torch.Tensor:
        core_mean = (core * magnitude).sum() / core.sum().clamp_min(1.0)
        ring_mean = (ring * magnitude).sum() / ring.sum().clamp_min(1.0)
        return ring_mean / core_mean.clamp_min(1e-08)

    reference_spread = ring_to_core(ref_magnitude)
    candidate_spread = ring_to_core(cand_magnitude)
    spread_ratio = candidate_spread / reference_spread.clamp_min(1e-08)
    return {
        "coherent_edge_retention": float(retention.item()),
        "coherent_edge_phase": float(phase.item()),
        "coherent_edge_spread_ratio": float(spread_ratio.item()),
        "coherent_edge_support_fraction": float(core.mean().item()),
    }
