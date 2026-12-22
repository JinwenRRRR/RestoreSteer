from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _local_mean(value: torch.Tensor, kernel: int) -> torch.Tensor:
    return F.avg_pool2d(
        value, kernel_size=kernel, stride=1, padding=kernel // 2, count_include_pad=False
    )


def _gaussian_kernel(value: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    radius = kernel_size // 2
    coordinates = torch.arange(-radius, radius + 1, device=value.device, dtype=value.dtype)
    kernel_1d = torch.exp(-0.5 * (coordinates / sigma).square())
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-12)
    return kernel_1d[:, None] * kernel_1d[None, :]


def _gaussian_lowpass(value: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """Zero-phase low pass without resizing or a new sampling lattice."""
    kernel = _gaussian_kernel(value, kernel_size, sigma)
    kernel = kernel.view(1, 1, kernel_size, kernel_size).expand(value.shape[1], 1, -1, -1)
    radius = kernel_size // 2
    padding_mode = (
        "reflect" if value.shape[-2] > radius and value.shape[-1] > radius else "replicate"
    )
    padded = F.pad(value, (radius, radius, radius, radius), mode=padding_mode)
    return F.conv2d(padded, kernel, groups=value.shape[1])


def _gradient_energy(value: torch.Tensor, kernel: int) -> torch.Tensor:
    horizontal = F.pad(value[..., 1:] - value[..., :-1], (0, 1, 0, 0))
    vertical = F.pad(value[..., 1:, :] - value[..., :-1, :], (0, 0, 0, 1))
    return _local_mean(horizontal.square() + vertical.square(), kernel)


def _gradient_components(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    horizontal = F.pad(value[..., 1:] - value[..., :-1], (0, 1, 0, 0))
    vertical = F.pad(value[..., 1:, :] - value[..., :-1, :], (0, 0, 0, 1))
    return (horizontal, vertical)


def _structure_tensor_coherence(value: torch.Tensor, kernel: int) -> torch.Tensor:
    """Continuous orientation evidence in [0, 1], without a task threshold."""
    horizontal, vertical = _gradient_components(value)
    xx = _local_mean(horizontal.square(), kernel)
    yy = _local_mean(vertical.square(), kernel)
    xy = _local_mean(horizontal * vertical, kernel)
    numerator = ((xx - yy).square() + 4.0 * xy.square()).clamp_min(0.0).sqrt()
    return (numerator / (xx + yy + 1e-08)).clamp(0.0, 1.0)


def _spatial_median(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(2).median(dim=2).values[..., None, None]


def _separable_gaussian_lowpass(value: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    coordinates = torch.arange(-radius, radius + 1, device=value.device, dtype=value.dtype)
    kernel = torch.exp(-0.5 * (coordinates / float(sigma)).square())
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    channels = value.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    padding_mode = (
        "reflect" if value.shape[-2] > radius and value.shape[-1] > radius else "replicate"
    )
    padded = F.pad(value, (radius, radius, 0, 0), mode=padding_mode)
    filtered = F.conv2d(padded, horizontal, groups=channels)
    padded = F.pad(filtered, (0, 0, radius, radius), mode=padding_mode)
    return F.conv2d(padded, vertical, groups=channels)
