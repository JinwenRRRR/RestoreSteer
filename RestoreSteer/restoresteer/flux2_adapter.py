from __future__ import annotations

import torch


def _retrieve_mode(encoder_output):
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("VAE encoder output exposes neither latent_dist nor latents")


class Flux2VAEAdapter:
    """Differentiable FLUX.2 VAE adapter with no trainable state."""

    def __init__(self, pipeline, height: int, width: int) -> None:
        self.pipeline = pipeline
        self.height = int(height)
        self.width = int(width)
        multiple = int(pipeline.vae_scale_factor) * 2
        if self.height % multiple or self.width % multiple:
            raise ValueError(
                f"FLUX.2 output size must be divisible by {multiple}, got {self.width}x{self.height}"
            )
        self.packed_height = self.height // multiple
        self.packed_width = self.width // multiple

    def _bn_stats(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.pipeline.vae.bn.running_mean.to(value.device, value.dtype)
        variance = self.pipeline.vae.bn.running_var.to(value.device, value.dtype)
        mean = mean.view(1, -1, 1, 1)
        std = torch.sqrt(
            variance.view(1, -1, 1, 1) + float(self.pipeline.vae.config.batch_norm_eps)
        )
        return (mean, std)

    def unpack(self, packed_latents: torch.Tensor) -> torch.Tensor:
        if packed_latents.ndim != 3:
            raise ValueError("FLUX.2 packed latents must have shape [batch,tokens,channels]")
        batch, tokens, channels = packed_latents.shape
        expected = self.packed_height * self.packed_width
        if tokens != expected:
            raise ValueError(
                f"FLUX.2 token count {tokens} does not match output grid {self.packed_height}x{self.packed_width}={expected}"
            )
        return packed_latents.permute(0, 2, 1).reshape(
            batch, channels, self.packed_height, self.packed_width
        )

    def pack(self, normalized_patch_latents: torch.Tensor) -> torch.Tensor:
        if normalized_patch_latents.ndim != 4:
            raise ValueError("FLUX.2 patch latents must have shape [B,C,H,W]")
        return self.pipeline._pack_latents(normalized_patch_latents)

    @torch.no_grad()
    def decode(self, packed_latents: torch.Tensor) -> torch.Tensor:
        return self.decode_with_grad(packed_latents)

    def decode_with_grad(self, packed_latents: torch.Tensor) -> torch.Tensor:
        normalized = self.unpack(packed_latents).to(self.pipeline.vae.dtype)
        mean, std = self._bn_stats(normalized)
        patch_latents = normalized * std + mean
        vae_latents = self.pipeline._unpatchify_latents(patch_latents)
        return self.pipeline.vae.decode(vae_latents, return_dict=False)[0].float()

    @torch.no_grad()
    def encode(self, rgb_neg1_to_1: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        vae_input = rgb_neg1_to_1.to(self.pipeline._execution_device, self.pipeline.vae.dtype)
        encoded = _retrieve_mode(self.pipeline.vae.encode(vae_input))
        patch_latents = self.pipeline._patchify_latents(encoded)
        mean, std = self._bn_stats(patch_latents)
        normalized = (patch_latents - mean) / std
        return self.pack(normalized).to(dtype=output_dtype)

    @torch.no_grad()
    def cycle_compensated_delta(
        self, base_rgb: torch.Tensor, corrected_rgb: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        encoded = self.encode(
            torch.cat([base_rgb, corrected_rgb], dim=0), output_dtype=output_dtype
        )
        base_latent, corrected_latent = encoded.chunk(2, dim=0)
        return corrected_latent - base_latent


def adapter_factory_for_backend(backend: str):
    backend = str(backend).lower().replace(".", "")
    if backend == "qwen":
        from .qwen_adapter import QwenVAEAdapter

        return QwenVAEAdapter
    if backend == "flux2":
        return Flux2VAEAdapter
    raise ValueError(f"unsupported flow backend {backend!r}")
