from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .filters import _gaussian_lowpass

_TASKS = {"HAZE", "BLUR", "SUPER_RESOLUTION", "LOW_LIGHT", "NOISE", "COLORIZATION"}


def _task_name(task: str) -> str:
    value = str(task).upper().replace("-", "_")
    if value == "SR":
        value = "SUPER_RESOLUTION"
    if value == "LOWLIGHT":
        value = "LOW_LIGHT"
    if value not in _TASKS:
        raise ValueError(f"unsupported primary structure-gate task: {task}")
    return value


def _to_01(value: torch.Tensor) -> torch.Tensor:
    if value.ndim != 4 or value.shape[1] != 3:
        raise ValueError("primary structure gate expects BCHW RGB tensors")
    return ((value.detach().float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _luma(value: torch.Tensor) -> torch.Tensor:
    weights = value.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
    return (value[:, :3] * weights).sum(dim=1, keepdim=True)


def _resize_common(
    nominal: torch.Tensor,
    target: torch.Tensor,
    observation: torch.Tensor,
    *,
    task: str,
    analysis_long_side: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nominal = _to_01(nominal)
    target = _to_01(target).to(nominal)
    observation = _to_01(observation).to(nominal)
    if nominal.shape[0] != target.shape[0] or nominal.shape[0] != observation.shape[0]:
        raise ValueError("primary structure-gate batch sizes differ")
    if task == "SUPER_RESOLUTION":
        common_size = tuple((int(v) for v in observation.shape[-2:]))
        nominal = F.interpolate(
            nominal, size=common_size, mode="bicubic", align_corners=False, antialias=True
        )
        target = F.interpolate(
            target, size=common_size, mode="bicubic", align_corners=False, antialias=True
        )
    else:
        common_size = tuple((int(v) for v in nominal.shape[-2:]))
        if tuple(target.shape[-2:]) != common_size:
            target = F.interpolate(target, size=common_size, mode="bilinear", align_corners=False)
        if tuple(observation.shape[-2:]) != common_size:
            observation = F.interpolate(
                observation, size=common_size, mode="bilinear", align_corners=False
            )
    height, width = nominal.shape[-2:]
    longest = max(height, width)
    if longest > int(analysis_long_side):
        ratio = float(analysis_long_side) / float(longest)
        size = (max(24, round(height * ratio)), max(24, round(width * ratio)))
        nominal = F.interpolate(nominal, size=size, mode="area")
        target = F.interpolate(target, size=size, mode="area")
        observation = F.interpolate(observation, size=size, mode="area")
    return (nominal, target, observation)


def _odd_kernel(sigma: float) -> int:
    return max(3, int(math.ceil(6.0 * float(sigma))) | 1)


def _local_standardize(value: torch.Tensor, kernel: int = 15) -> torch.Tensor:
    mean = F.avg_pool2d(
        value, kernel_size=kernel, stride=1, padding=kernel // 2, count_include_pad=False
    )
    second = F.avg_pool2d(
        value.square(), kernel_size=kernel, stride=1, padding=kernel // 2, count_include_pad=False
    )
    std = (second - mean.square()).clamp_min(1e-05).sqrt()
    return ((value - mean) / std).clamp(-3.0, 3.0) / 3.0


def _gradient(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kernel_x = (
        value.new_tensor(((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))).view(1, 1, 3, 3)
        / 8.0
    )
    kernel_y = kernel_x.transpose(-1, -2)
    padded = F.pad(value, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, kernel_x)
    gy = F.conv2d(padded, kernel_y)
    magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
    return (gx, gy, magnitude)


@torch.no_grad()
def observation_anchored_second_structure_certificate(
    nominal: torch.Tensor,
    observation: torch.Tensor,
    *,
    task: str,
    analysis_long_side: int = 256,
    maximum_phase: float = 0.8,
    minimum_support_fraction: float = 0.02,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Decide whether the second alignment needs geometry before constructing a proposal.

    Unlike :func:`task_invariant_primary_structure_certificate`, this gate has
    no candidate/target argument.  It compares the nominal endpoint only with
    the fixed degraded observation after retaining their common, locally
    standardized structural band.  Consequently Similarity-SVF optimization
    cannot influence its own activation decision.
    """
    task = _task_name(task)
    if int(analysis_long_side) < 32:
        raise ValueError("analysis_long_side must be at least 32")
    if not -1.0 <= float(maximum_phase) <= 1.0:
        raise ValueError("maximum_phase must lie in [-1,1]")
    if not 0.0 <= float(minimum_support_fraction) <= 1.0:
        raise ValueError("minimum_support_fraction must lie in [0,1]")
    nominal_rgb, _, observation_rgb = _resize_common(
        nominal, nominal, observation, task=task, analysis_long_side=analysis_long_side
    )
    nominal_y = _luma(nominal_rgb)
    observation_y = _luma(observation_rgb)
    base_sigma = {
        "NOISE": 2.4,
        "BLUR": 2.2,
        "SUPER_RESOLUTION": 1.4,
        "LOW_LIGHT": 1.2,
        "HAZE": 1.5,
        "COLORIZATION": 1.4,
    }[task]
    base_kernel = _odd_kernel(base_sigma)
    nominal_structure = _local_standardize(_gaussian_lowpass(nominal_y, base_kernel, base_sigma))
    observation_structure = _local_standardize(
        _gaussian_lowpass(observation_y, base_kernel, base_sigma)
    )
    reliability = torch.ones_like(nominal_structure)
    ngx, ngy, nmag = _gradient(nominal_structure)
    ogx, ogy, omag = _gradient(observation_structure)
    combined = torch.maximum(nmag, omag)
    floor = torch.quantile(combined.flatten(1), 0.75, dim=1).view(-1, 1, 1, 1)
    support = (combined >= floor).to(combined) * reliability
    phase_map = (ngx * ogx + ngy * ogy) / (nmag * omag).clamp_min(1e-08)
    mismatch = support * (phase_map <= maximum_phase).to(support)
    mismatch_mass = mismatch.sum()
    support_fraction = mismatch_mass / reliability.sum().clamp_min(1e-08)
    mismatch_phase = (mismatch * phase_map).sum() / mismatch_mass.clamp_min(1e-08)
    required = bool(mismatch_mass > 0 and support_fraction >= float(minimum_support_fraction))
    reason = (
        "observation_anchored_structure_mismatch"
        if required
        else "observation_anchored_structure_consistent"
    )
    diagnostics: dict[str, object] = {
        "required": required,
        "artifact_required": False,
        "geometry_required": required,
        "reason": reason,
        "task": task,
        "edge_phase": float(mismatch_phase.item()) if mismatch_mass > 0 else 1.0,
        "edge_retention": 1.0,
        "edge_spread_ratio": 1.0,
        "edge_support_fraction": float(support_fraction.item()),
        "maximum_phase": float(maximum_phase),
        "minimum_support_fraction": float(minimum_support_fraction),
        "base_sigma": float(base_sigma),
        "uses_structure_target": False,
        "uses_rgb_difference": False,
        "lookahead": False,
    }
    debug = {
        "observation_second_gate_nominal_structure": nominal_structure.repeat(1, 3, 1, 1),
        "observation_second_gate_observation_structure": observation_structure.repeat(1, 3, 1, 1),
        "observation_second_gate_mismatch": mismatch.repeat(1, 3, 1, 1) * 2.0 - 1.0,
    }
    return (diagnostics, debug)
