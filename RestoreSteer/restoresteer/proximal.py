"""Bounded latent residual optimization with the frozen VAE."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .adam import AdamEndpointOptimizer, EndpointOptimizerContext
from .flow_prior import tensor_rms
from .scores import compatibility_terms_to_float


@dataclass
class FlowLatentProximalRecord:
    step: int
    tau: float
    candidate: bool
    lambda_value: float = 0.0
    operator: str = "forward_only_uncertainty_aware_observation_likelihood"
    operator_is_proxy: bool = True
    operator_is_learned: bool = False
    update_mode: str = "flow_latent_dc"
    control_phase: str = "latent_proximal"
    action_kind: str = "none"
    observation_error_l1: float | None = None
    observation_metric: str = "degraded_pixel_l1"
    observation_score: float | None = None
    observation_target_score: float | None = None
    proposal_observation_score: float | None = None
    injected_observation_score: float | None = None
    compatibility_terms: dict[str, float] | None = None
    injected_compatibility_terms: dict[str, float] | None = None
    observation_improved: bool | None = None
    stability_policy: str = "hard_gate"
    search_mode: str = "full_latent"
    minimum_gradient_ratio: float = 0.0
    nominal_gradient_l1: float | None = None
    proposal_gradient_l1: float | None = None
    proposal_gradient_ratio: float | None = None
    detail_guard_rejected_count: int = 0
    native_ratio_guard_rejected_count: int = 0
    optimization_iterations: int = 0
    endpoint_optimizer: str = "adam"
    optimizer_backward_evaluations: int = 0
    optimizer_auxiliary_evaluations: int = 0
    optimizer_fallback_used: bool = False
    optimizer_fallback_reason: str | None = None
    optimizer_minimum_steps: int = 0
    optimizer_plateau_relative_tolerance: float = 0.0
    optimizer_plateau_patience: int = 0
    optimization_trials: list[dict] | None = None
    sigma_current: float | None = None
    sigma_next: float | None = None
    data_coefficient: float | None = None
    native_step_l2: float | None = None
    endpoint_delta_l2: float | None = None
    time_aligned_delta_l2: float | None = None
    latent_delta_l2: float | None = None
    latent_to_native_ratio: float | None = None
    transport_coefficient: float | None = None
    endpoint_transport_scale: float = 1.0
    transport_candidates: list[dict] | None = None
    propagated_pareto_epsilon: float | None = None
    observation_target_relative_reduction: float | None = None
    current_minimum_relative_improvement: float | None = None
    current_minimum_improvement: float | None = None
    acceptance_mode: str | None = None
    same_time_native_velocity_reestimated: bool = False
    same_time_candidate_count: int = 0
    same_time_realized_candidate_count: int = 0
    same_time_native_observation_score: float | None = None
    same_time_observation_score: float | None = None
    same_time_native_geometry_score: float | None = None
    same_time_geometry_score: float | None = None
    native_detail_score: float | None = None
    selected_detail_score: float | None = None
    target_realization_rms: float | None = None
    endpoint_fraction: float | None = None
    scheduler_transport_coefficient: float | None = None
    rebound_reference_score: float | None = None
    rebound_relative_threshold: float | None = None
    rebound_triggered: bool | None = None
    checkpoint_local_independent: bool = False
    checkpoint_scale_multiplier: float = 1.0
    effective_transport_scales: list[float] | None = None
    lazy_minimum_certificate: bool = False
    same_time_fallback_used: bool = False
    selected_transport_scale: float | None = None
    rejection_reason: str | None = None
    injected: bool = False
    vae_decodes: int = 0
    vae_encodes: int = 0
    prior_probe_forwards: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class LatentProximalSolver:
    def __init__(
        self,
        *,
        schedule,
        observation,
        width,
        height,
        observer,
        adapter,
        consistency,
        geometry,
        detail,
    ):
        self.height = height
        self.width = width
        self.num_steps = schedule.steps
        self.consistency_energy = consistency
        self.update_mode = "restoresteer_late_flow_latent_dc"
        self.observation_metric = "forward_only_uncertainty_aware_observation_likelihood"
        self.flow_observer = observer
        self.beta = 1.0
        self._candidate_step_indices = {s - 1 for s in schedule.late}
        self.relative_reduction = 0.5
        self.minimum_improvement = 0.002
        self.optimizer_steps = 8
        self.optimizer_minimum_steps = 4
        self.optimizer_plateau_relative_tolerance = 0.005
        self.optimizer_plateau_patience = 2
        self.optimizer_lr = 0.03
        self.endpoint_optimizer = "adam"
        self.force_full_optimizer_steps = False
        self.candidate_score_epsilon_absolute = 0.0
        self.candidate_score_epsilon_relative = 0.01
        self.latent_regularization = 0.02
        self.stable_preservation = 0.05
        self.max_endpoint_delta_rms = 0.3
        self.search_mode = "full_latent"
        self.edge_preservation = 0.0
        self.minimum_gradient_ratio = 0.0
        self.adapter_factory = adapter
        self.records = []
        self._adapter = None
        self._interventions = 0
        self.transport_scales = (0.0, 0.25, 1.0)
        self.pareto_epsilon_absolute = 0.0
        self.pareto_epsilon_relative = 0.01
        self.current_minimum_relative_improvement = 0.01
        self.geometry_energy = geometry
        self.detail_observer = detail
        self.minimum_detail_retention = 0.95
        self.maximum_same_time_candidates = 2
        self.same_time_geometry_epsilon_absolute = 0.002
        self.checkpoint_scale_multipliers = dict(
            zip(
                (s - 1 for s in schedule.late), (1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125, 0.0625)
            )
        )

    def _is_candidate(self, step: int) -> bool:
        return step in self._candidate_step_indices

    @torch.no_grad()
    def _observation_evaluation(self, rgb_neg1: torch.Tensor) -> tuple[float, dict[str, float]]:
        evaluator = getattr(self.consistency_energy, "evaluate", None)
        result = evaluator(rgb_neg1) if callable(evaluator) else self.consistency_energy(rgb_neg1)
        return (
            float(result.score.detach().float().item()),
            compatibility_terms_to_float(result.terms),
        )

    @staticmethod
    def _image_gradients(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (value[..., 1:, :] - value[..., :-1, :], value[..., :, 1:] - value[..., :, :-1])

    @classmethod
    def _gradient_l1(cls, value: torch.Tensor) -> torch.Tensor:
        dy, dx = cls._image_gradients(value.float())
        return 0.5 * (dy.abs().mean() + dx.abs().mean())

    def _loss(
        self,
        decoded: torch.Tensor,
        delta: torch.Tensor,
        current: torch.Tensor,
        stable_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        compatibility_values: dict[str, float] = {}
        compatibility = self.consistency_energy(decoded)
        observation_loss = compatibility.score
        compatibility_values = {
            f"compatibility_{key}": value
            for key, value in compatibility_terms_to_float(compatibility.terms).items()
        }
        proximal_loss = getattr(self.consistency_energy, "proximal_loss", None)
        latent_loss = (
            proximal_loss(delta) if callable(proximal_loss) else delta.float().square().mean()
        )
        latent_weight = float(
            getattr(self.consistency_energy, "proximal_weight", self.latent_regularization)
        )
        preservation_loss = (stable_weight * (decoded.float() - current.float()).abs()).mean()
        decoded_y, decoded_x = self._image_gradients(decoded)
        current_y, current_x = self._image_gradients(current)
        edge_loss = 0.5 * (
            (decoded_y.float() - current_y.float()).abs().mean()
            + (decoded_x.float() - current_x.float()).abs().mean()
        )
        target_loss_fn = getattr(self.consistency_energy, "target_loss", None)
        target_loss = target_loss_fn(decoded) if callable(target_loss_fn) else decoded.new_zeros(())
        target_weight = float(getattr(self.consistency_energy, "target_weight", 0.0))
        total = (
            observation_loss
            + latent_weight * latent_loss
            + self.stable_preservation * preservation_loss
            + self.edge_preservation * edge_loss
            + target_weight * target_loss
        )
        return (
            total,
            {
                "observation_objective": float(observation_loss.detach().item()),
                **compatibility_values,
                "latent_regularization": float(latent_loss.detach().item()),
                "latent_regularization_weight": latent_weight,
                "stable_preservation": float(preservation_loss.detach().item()),
                "edge_preservation": float(edge_loss.detach().item()),
                "projection_target": float(target_loss.detach().item()),
                "projection_target_weight": target_weight,
                "total_objective": float(total.detach().item()),
            },
        )

    def _project_delta_rms(self, delta: torch.Tensor) -> None:
        with torch.no_grad():
            rms = tensor_rms(delta)
            if float(rms.item()) > self.max_endpoint_delta_rms:
                delta.mul_(self.max_endpoint_delta_rms / (rms + 1e-12))

    def _optimize_endpoint(
        self,
        endpoint_latents: torch.Tensor,
        current: torch.Tensor,
        stable_weight: torch.Tensor,
        target_error: float,
        record: FlowLatentProximalRecord,
        minimum_improvement_override: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float | None]:
        minimum_improvement = (
            self.minimum_improvement
            if minimum_improvement_override is None
            else float(minimum_improvement_override)
        )
        if minimum_improvement < 0:
            raise ValueError("minimum improvement override must be non-negative")
        initial_delta = torch.zeros_like(endpoint_latents, dtype=torch.float32)
        self._project_delta_rms(initial_delta)
        trials: list[dict] = []
        candidates: list[tuple[float, float, float, float, torch.Tensor, torch.Tensor]] = []
        decode_count = 0
        with torch.inference_mode(False), torch.enable_grad():
            base = endpoint_latents.detach().clone().float()
            current_ref = current.detach().clone().float()
            stable_ref = stable_weight.detach().clone().float()
            delta = torch.nn.Parameter(initial_delta.detach().clone().float())
            nominal_gradient = float(self._gradient_l1(current_ref).detach().item())
            record.nominal_gradient_l1 = nominal_gradient

            def evaluate(
                candidate_delta: torch.Tensor,
                label: str,
                iteration: int,
                metadata: dict | None = None,
            ) -> float:
                nonlocal decode_count
                with torch.no_grad():
                    decoded = self._adapter.decode_with_grad(base + candidate_delta).float()
                    decode_count += 1
                    error, compatibility_terms = self._observation_evaluation(decoded)
                    rms = float(tensor_rms(candidate_delta).item())
                    gradient = float(self._gradient_l1(decoded).item())
                    gradient_ratio = gradient / max(nominal_gradient, 1e-12)
                    time_rms = float(record.data_coefficient) * self.beta * rms
                    native_ratio = time_rms / max(float(record.native_step_l2), 1e-12)
                    trial = {
                        "label": label,
                        "iteration": iteration,
                        "observation_error_l1": error,
                        "observation_score": error,
                        "observation_metric": self.observation_metric,
                        "compatibility_terms": compatibility_terms,
                        "endpoint_delta_rms": rms,
                        "gradient_l1": gradient,
                        "gradient_ratio": gradient_ratio,
                        "latent_to_native_ratio": native_ratio,
                        "target_reached": error <= target_error,
                    }
                    if metadata:
                        trial.update(metadata)
                    trials.append(trial)
                    candidates.append(
                        (
                            error,
                            rms,
                            gradient_ratio,
                            native_ratio,
                            candidate_delta.detach().clone(),
                            decoded.detach().clone(),
                        )
                    )
                    return error

            def loss_fn(candidate_delta: torch.Tensor):
                nonlocal decode_count
                decoded = self._adapter.decode_with_grad(base + candidate_delta).float()
                decode_count += 1
                return self._loss(decoded, candidate_delta, current_ref, stable_ref)

            evaluate(delta, "initial", 0)
            strategy = AdamEndpointOptimizer()
            result = strategy.run(
                EndpointOptimizerContext(
                    delta=delta,
                    loss_fn=loss_fn,
                    evaluate_fn=evaluate,
                    project_fn=self._project_delta_rms,
                    target_error=target_error,
                    steps=self.optimizer_steps,
                    learning_rate=self.optimizer_lr,
                    minimum_steps=self.optimizer_minimum_steps,
                    plateau_relative_tolerance=self.optimizer_plateau_relative_tolerance,
                    plateau_patience=self.optimizer_plateau_patience,
                    force_full_steps=self.force_full_optimizer_steps,
                )
            )
            record.optimization_iterations = result.iterations
            record.optimizer_backward_evaluations = result.backward_evaluations
            record.optimizer_auxiliary_evaluations = result.auxiliary_evaluations
            record.optimizer_fallback_used = result.fallback_used
            record.optimizer_fallback_reason = result.fallback_reason
        record.vae_decodes += decode_count
        record.optimization_trials = trials
        observation_improved = [
            item
            for item in candidates
            if item[0] <= float(record.observation_score) - minimum_improvement
        ]
        record.detail_guard_rejected_count = sum(
            (item[2] < self.minimum_gradient_ratio for item in observation_improved)
        )
        detail_safe = [
            item for item in observation_improved if item[2] >= self.minimum_gradient_ratio
        ]
        record.native_ratio_guard_rejected_count = 0
        improved = detail_safe
        if not improved:
            if observation_improved:
                record.rejection_reason = "native_ratio_guard" if detail_safe else "detail_guard"
            return (None, None, None)
        feasible = [item for item in improved if item[0] <= target_error]
        selection_pool = feasible if feasible else improved
        best_error = min((item[0] for item in selection_pool))
        epsilon = (
            self.candidate_score_epsilon_absolute
            + self.candidate_score_epsilon_relative * abs(best_error)
        )
        near_best = [item for item in selection_pool if item[0] <= best_error + epsilon]
        selected = min(near_best, key=lambda item: item[1])
        error, _, gradient_ratio, _, selected_delta, selected_image = selected
        record.proposal_gradient_ratio = float(gradient_ratio)
        record.proposal_gradient_l1 = float(self._gradient_l1(selected_image).detach().item())
        return (selected_delta, selected_image, float(error))
