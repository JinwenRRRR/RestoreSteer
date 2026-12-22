from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass
class CompatibilityResult:
    """A scalar energy, a residual-like vector, and named diagnostics."""

    score: torch.Tensor
    residual: torch.Tensor
    terms: dict[str, torch.Tensor]


def compatibility_terms_to_float(terms: Mapping[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.detach().float().mean().item()) for key, value in terms.items()}
