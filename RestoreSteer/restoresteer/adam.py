from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

LossFn = Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, float]]]
EvaluateFn = Callable[[torch.Tensor, str, int, dict | None], float]
ProjectFn = Callable[[torch.Tensor], None]


@dataclass
class EndpointOptimizerContext:
    delta: torch.nn.Parameter
    loss_fn: LossFn
    evaluate_fn: EvaluateFn
    project_fn: ProjectFn
    target_error: float
    steps: int
    learning_rate: float
    minimum_steps: int = 0
    plateau_relative_tolerance: float = 0.0
    plateau_patience: int = 0
    force_full_steps: bool = False


@dataclass
class EndpointOptimizerResult:
    iterations: int
    backward_evaluations: int
    auxiliary_evaluations: int = 0
    fallback_used: bool = False
    fallback_reason: str | None = None


class EndpointOptimizerStrategy:
    name = "base"

    def run(self, context: EndpointOptimizerContext) -> EndpointOptimizerResult:
        raise NotImplementedError

    @staticmethod
    def should_stop(context: EndpointOptimizerContext, error: float) -> bool:
        return error <= context.target_error and (not context.force_full_steps)


class AdamEndpointOptimizer(EndpointOptimizerStrategy):
    """The original projected Adam implementation, preserved as reference."""

    name = "adam"

    def run(self, context: EndpointOptimizerContext) -> EndpointOptimizerResult:
        optimizer = torch.optim.Adam([context.delta], lr=context.learning_rate)
        iterations = 0
        realized_errors: list[float] = []
        for iteration in range(1, context.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss, values = context.loss_fn(context.delta)
            loss.backward()
            optimizer.step()
            context.project_fn(context.delta)
            error = context.evaluate_fn(context.delta, self.name, iteration, values)
            realized_errors.append(float(error))
            iterations = iteration
            minimum_completed = iteration >= max(0, int(context.minimum_steps))
            target_reached = self.should_stop(context, error)
            plateau = False
            patience = max(0, int(context.plateau_patience))
            tolerance = max(0.0, float(context.plateau_relative_tolerance))
            if minimum_completed and patience > 0 and (tolerance > 0):
                required = patience + 1
                if len(realized_errors) >= required:
                    recent = realized_errors[-required:]
                    relative_gains = [
                        (left - right) / max(abs(left), 1e-12)
                        for left, right in zip(recent, recent[1:])
                    ]
                    plateau = all((gain < tolerance for gain in relative_gains))
            if minimum_completed and (target_reached or plateau):
                break
        return EndpointOptimizerResult(iterations, iterations)
