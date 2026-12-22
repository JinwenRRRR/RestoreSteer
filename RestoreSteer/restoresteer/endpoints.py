from __future__ import annotations

import torch


def same_noise_live_latents(
    live_latents: torch.Tensor, clean_endpoint_delta: torch.Tensor, *, sigma: float
) -> torch.Tensor:
    """Replace the clean estimate while retaining its current noise carrier."""
    if not 0.0 <= float(sigma) < 1.0:
        raise ValueError("same-noise clean replacement requires sigma in [0,1)")
    if clean_endpoint_delta.shape != live_latents.shape:
        raise ValueError("clean endpoint delta and live latent shapes differ")
    return live_latents + (1.0 - float(sigma)) * clean_endpoint_delta.to(live_latents)


def endpoint_from_reestimated_velocity(
    live_latents: torch.Tensor, velocity: torch.Tensor, *, sigma: float
) -> torch.Tensor:
    """Recover the clean endpoint using velocity evaluated at this live state."""
    if not 0.0 <= float(sigma) < 1.0:
        raise ValueError("endpoint reconstruction requires sigma in [0,1)")
    if velocity.shape != live_latents.shape:
        raise ValueError("velocity and live latent shapes differ")
    return live_latents - float(sigma) * velocity.to(live_latents)
