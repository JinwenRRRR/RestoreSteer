from __future__ import annotations

import torch


@torch.no_grad()
def target_residual_response_certificates(
    target: torch.Tensor, baseline: torch.Tensor, candidate: torch.Tensor
) -> dict[str, float]:
    """Certify that a same-time trial responds along its current target residual.

    This is a current-time controllability check, not a future-step lookahead.
    It rejects a small latent write when frozen-Qwen re-estimation turns it into
    an unrelated image-space block or other off-target semantic response.
    """
    if not target.shape == baseline.shape == candidate.shape:
        raise ValueError("target, baseline, and candidate image shapes differ")
    desired = target.float() - baseline.float()
    realized = candidate.float() - baseline.float()
    desired_norm = desired.square().sum().sqrt().clamp_min(1e-12)
    realized_norm = realized.square().sum().sqrt().clamp_min(1e-12)
    dot = (desired * realized).sum()
    cosine = (dot / (desired_norm * realized_norm)).clamp(-1.0, 1.0)
    projection = (dot / desired.square().sum().clamp_min(1e-12)).clamp_min(0.0)
    orthogonal = realized - projection * desired
    orthogonal_ratio = (orthogonal.square().sum().sqrt() / realized_norm).clamp_min(0.0)
    return {
        "target_residual_rms": float(
            (candidate.float() - target.float()).square().mean().sqrt().item()
        ),
        "realized_response_rms": float(realized.square().mean().sqrt().item()),
        "target_response_cosine": float(cosine.item()),
        "orthogonal_response_ratio": float(orthogonal_ratio.item()),
    }


def ownership_corrected_live_latents(
    candidate_live_latents: torch.Tensor,
    endpoint_correction: torch.Tensor,
    *,
    sigma: float,
    strength: float,
) -> torch.Tensor:
    if candidate_live_latents.shape != endpoint_correction.shape:
        raise ValueError("live latent and endpoint correction shapes differ")
    if not 0.0 <= float(sigma) < 1.0:
        raise ValueError("ownership correction requires sigma in [0,1)")
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("ownership correction strength must lie in [0,1]")
    return candidate_live_latents + (1.0 - float(sigma)) * float(strength) * endpoint_correction.to(
        candidate_live_latents
    )
