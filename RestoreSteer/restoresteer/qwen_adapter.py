from __future__ import annotations

import torch


def _retrieve_mode(encoder_output):
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("VAE encoder output exposes neither latent_dist nor latents")


class QwenVAEAdapter:
    """Parameter-free bridge between Qwen packed flow latents and RGB tensors."""

    def __init__(self, pipeline, height: int, width: int) -> None:
        self.pipeline = pipeline
        self.height = int(height)
        self.width = int(width)

    def _stats(self, device: torch.device, dtype: torch.dtype):
        mean = torch.tensor(self.pipeline.vae.config.latents_mean, device=device, dtype=dtype).view(
            1, self.pipeline.vae.config.z_dim, 1, 1, 1
        )
        std = torch.tensor(self.pipeline.vae.config.latents_std, device=device, dtype=dtype).view(
            1, self.pipeline.vae.config.z_dim, 1, 1, 1
        )
        return (mean, std)

    def unpack(self, packed_latents: torch.Tensor) -> torch.Tensor:
        return self.pipeline._unpack_latents(
            packed_latents, self.height, self.width, self.pipeline.vae_scale_factor
        )

    def pack(self, normalized_latents: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, latent_h, latent_w = normalized_latents.shape
        if frames != 1:
            raise ValueError(f"expected one image frame, got {frames}")
        return self.pipeline._pack_latents(normalized_latents, batch, channels, latent_h, latent_w)

    @torch.no_grad()
    def decode(self, packed_latents: torch.Tensor) -> torch.Tensor:
        return self.decode_with_grad(packed_latents)

    def decode_with_grad(self, packed_latents: torch.Tensor) -> torch.Tensor:
        """Decode packed latents without disabling autograd.

        Existing callbacks continue to use :meth:`decode` under ``no_grad``.
        Flow latent-proximal control uses this explicit entrypoint to optimize
        only a temporary endpoint delta while every VAE parameter stays frozen.
        """
        normalized = self.unpack(packed_latents).to(self.pipeline.vae.dtype)
        mean, std = self._stats(normalized.device, normalized.dtype)
        vae_latents = normalized * std + mean
        return self.pipeline.vae.decode(vae_latents, return_dict=False)[0][:, :, 0].float()

    @torch.no_grad()
    def encode(self, rgb_neg1_to_1: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        vae_input = rgb_neg1_to_1.to(self.pipeline._execution_device, self.pipeline.vae.dtype)
        vae_input = vae_input.unsqueeze(2)
        encoded = _retrieve_mode(self.pipeline.vae.encode(vae_input))
        mean, std = self._stats(encoded.device, encoded.dtype)
        normalized = (encoded - mean) / std
        return self.pack(normalized).to(dtype=output_dtype)

    @torch.no_grad()
    def cycle_compensated_delta(
        self, base_rgb: torch.Tensor, corrected_rgb: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        pair = torch.cat([base_rgb, corrected_rgb], dim=0)
        encoded_pair = self.encode(pair, output_dtype=output_dtype)
        base_latent, corrected_latent = encoded_pair.chunk(2, dim=0)
        return corrected_latent - base_latent
