"""ObsRefine at the eight owned late checkpoints."""

from __future__ import annotations

from typing import Any

import torch

from .flow_prior import tensor_rms
from .proximal import FlowLatentProximalRecord, LatentProximalSolver


class ObsRefine(LatentProximalSolver):
    def _checkpoint_scale_multiplier(self, step: int) -> float:
        return self.checkpoint_scale_multipliers.get(int(step), 1.0)

    @staticmethod
    def _call_energy(energy, image: torch.Tensor) -> float:
        evaluator = getattr(energy, "evaluate", None)
        result = evaluator(image) if callable(evaluator) else energy(image)
        return float(result.score.detach().float().item())

    def _geometry_score(self, image: torch.Tensor) -> float:
        return self._call_energy(self.geometry_energy, image)

    def _detail_score(self, image: torch.Tensor) -> float:
        return float(self.detail_observer.evaluate(image))

    def _same_time_endpoint(self, live_latents: torch.Tensor, state) -> tuple[torch.Tensor, int]:
        """Re-estimate the endpoint at the callback's current Flow time."""
        velocity, forwards = self.flow_observer.velocity_at(live_latents, state)
        endpoint = live_latents - float(state.next_sigma) * velocity.to(live_latents)
        return (endpoint, int(forwards))

    def _same_time_transaction(
        self,
        *,
        step: int,
        latents: torch.Tensor,
        state,
        endpoint_latents: torch.Tensor,
        current: torch.Tensor,
        observation_score: float,
        geometry_score: float,
        current_minimum_improvement: float,
        selected_delta: torch.Tensor,
        selected_error: float,
        record: FlowLatentProximalRecord,
        callback_kwargs: dict[str, Any],
    ):
        """Validate endpoint fractions by re-estimating velocity at the same time.

        Candidate probes never call the scheduler and never advance to the next
        Flow time.  ``alpha`` is solely an endpoint-correction fraction; the
        live-state write always uses the separate scheduler coefficient
        ``1 - sigma``.
        """
        native_detail = self._detail_score(current)
        record.native_detail_score = float(native_detail)
        record.same_time_native_observation_score = float(observation_score)
        record.same_time_native_geometry_score = float(geometry_score)
        record.acceptance_mode = "same_time_velocity_reestimated_epsilon_pareto"
        geometry_epsilon = (
            self.same_time_geometry_epsilon_absolute
            + self.pareto_epsilon_relative * abs(geometry_score)
        )
        scale_multiplier = self._checkpoint_scale_multiplier(step)
        fractions = tuple(
            sorted(
                set((0.0,) + tuple((scale_multiplier * scale for scale in self.transport_scales)))
            )
        )
        record.checkpoint_scale_multiplier = float(scale_multiplier)
        record.effective_transport_scales = [float(value) for value in fractions]
        trials: list[dict[str, Any]] = []
        proposal_feasible: list[dict[str, Any]] = []
        with torch.no_grad():
            for alpha in fractions:
                proposal_endpoint = endpoint_latents + alpha * selected_delta.to(endpoint_latents)
                proposal_image = self._adapter.decode(proposal_endpoint).float()
                record.vae_decodes += 1
                proposal_score, _ = self._observation_evaluation(proposal_image)
                proposal_geometry = self._geometry_score(proposal_image)
                proposal_detail = self._detail_score(proposal_image)
                observation_ok = bool(
                    alpha > 0 and proposal_score <= observation_score - current_minimum_improvement
                )
                geometry_ok = bool(proposal_geometry <= geometry_score + geometry_epsilon)
                detail_ok = bool(proposal_detail >= self.minimum_detail_retention * native_detail)
                trial = {
                    "endpoint_fraction": float(alpha),
                    "scheduler_transport_coefficient": float(record.data_coefficient),
                    "live_transport_scale": float(record.data_coefficient * alpha),
                    "proposal_observation_score": float(proposal_score),
                    "proposal_geometry_score": float(proposal_geometry),
                    "proposal_detail_score": float(proposal_detail),
                    "proposal_observation_improved": observation_ok,
                    "proposal_geometry_nonregression": geometry_ok,
                    "proposal_detail_nonregression": detail_ok,
                    "proposal_feasible": bool(observation_ok and geometry_ok and detail_ok),
                }
                trials.append(trial)
                if trial["proposal_feasible"]:
                    proposal_feasible.append(
                        {
                            "score": float(proposal_score),
                            "alpha": float(alpha),
                            "target_endpoint": proposal_endpoint,
                            "proposal_image": proposal_image,
                            "trial": trial,
                        }
                    )
        record.transport_candidates = trials
        if not proposal_feasible:
            record.observation_improved = False
            record.rejection_reason = "no_same_time_proposal_pareto_candidate"
            self.records.append(record)
            return callback_kwargs
        best_proposal_score = min((item["score"] for item in proposal_feasible))
        proposal_epsilon = self.pareto_epsilon_absolute + self.pareto_epsilon_relative * abs(
            best_proposal_score
        )
        proposal_best = min(proposal_feasible, key=lambda item: (item["score"], item["alpha"]))
        [
            item
            for item in proposal_feasible
            if item["score"] <= best_proposal_score + proposal_epsilon
        ]
        proposal_minimal = min(proposal_feasible, key=lambda item: item["alpha"])
        probe_candidates: list[dict[str, Any]] = []
        probe_order = (proposal_minimal, proposal_best)
        for item in probe_order:
            if all((existing["alpha"] != item["alpha"] for existing in probe_candidates)):
                probe_candidates.append(item)
            if len(probe_candidates) >= self.maximum_same_time_candidates:
                break
        record.same_time_candidate_count = 0
        realized_feasible: list[dict[str, Any]] = []
        for item in probe_candidates:
            record.same_time_candidate_count += 1
            alpha = float(item["alpha"])
            live_delta = float(record.data_coefficient) * alpha * selected_delta.to(latents)
            candidate_live = latents + live_delta
            item["trial"]["live_actuator"] = "scheduler_consistent_endpoint_transport"
            realized_endpoint, forwards = self._same_time_endpoint(candidate_live, state)
            record.prior_probe_forwards += forwards
            realized_image = self._adapter.decode(realized_endpoint).float()
            record.vae_decodes += 1
            realized_score, realized_terms = self._observation_evaluation(realized_image)
            realized_geometry = self._geometry_score(realized_image)
            realized_detail = self._detail_score(realized_image)
            endpoint_rms = float(tensor_rms(realized_endpoint - endpoint_latents).item())
            live_delta_rms = float(tensor_rms(live_delta).item())
            target_realization_rms = float(
                tensor_rms(realized_endpoint - item["target_endpoint"]).item()
            )
            observation_ok = bool(realized_score <= observation_score - current_minimum_improvement)
            geometry_ok = bool(realized_geometry <= geometry_score + geometry_epsilon)
            detail_ok = bool(realized_detail >= self.minimum_detail_retention * native_detail)
            item["trial"].update(
                {
                    "same_time_velocity_reestimated": True,
                    "realized_observation_score": float(realized_score),
                    "realized_geometry_score": float(realized_geometry),
                    "realized_detail_score": float(realized_detail),
                    "realized_endpoint_rms": endpoint_rms,
                    "live_delta_rms": live_delta_rms,
                    "target_realization_rms": target_realization_rms,
                    "realized_observation_improved": observation_ok,
                    "realized_geometry_nonregression": geometry_ok,
                    "realized_detail_nonregression": detail_ok,
                    "realized_pareto_feasible": bool(observation_ok and geometry_ok and detail_ok),
                }
            )
            if observation_ok and geometry_ok and detail_ok:
                realized_feasible.append(
                    {
                        "score": float(realized_score),
                        "endpoint_rms": endpoint_rms,
                        "selection_rms": endpoint_rms,
                        "geometry": float(realized_geometry),
                        "detail": float(realized_detail),
                        "alpha": alpha,
                        "image": realized_image,
                        "terms": realized_terms,
                        "live": candidate_live,
                        "live_delta": live_delta,
                        "target_realization_rms": target_realization_rms,
                    }
                )
                break
        record.same_time_fallback_used = bool(record.same_time_candidate_count > 1)
        record.same_time_realized_candidate_count = len(realized_feasible)
        if not realized_feasible:
            record.observation_improved = False
            record.rejection_reason = "no_same_time_realized_epsilon_pareto_candidate"
            self.records.append(record)
            return callback_kwargs
        best_score = min((item["score"] for item in realized_feasible))
        score_epsilon = self.pareto_epsilon_absolute + self.pareto_epsilon_relative * abs(
            best_score
        )
        [item for item in realized_feasible if item["score"] <= best_score + score_epsilon]
        selected = min(realized_feasible, key=lambda item: item["selection_rms"])
        callback_kwargs["latents"] = selected["live"]
        alpha = float(selected["alpha"])
        live_delta = selected["live_delta"]
        record.proposal_observation_score = float(selected_error)
        record.injected_observation_score = float(selected["score"])
        record.injected_compatibility_terms = selected["terms"]
        record.same_time_observation_score = float(selected["score"])
        record.same_time_geometry_score = float(selected["geometry"])
        record.selected_detail_score = float(selected["detail"])
        record.target_realization_rms = float(selected["target_realization_rms"])
        record.endpoint_fraction = alpha
        record.scheduler_transport_coefficient = float(record.data_coefficient)
        record.selected_transport_scale = alpha
        record.endpoint_transport_scale = alpha
        record.transport_coefficient = float(record.data_coefficient)
        record.time_aligned_delta_l2 = float(tensor_rms(live_delta).item())
        record.latent_delta_l2 = record.time_aligned_delta_l2
        record.latent_to_native_ratio = record.latent_delta_l2 / max(record.native_step_l2, 1e-12)
        record.compatibility_terms = {
            **(record.compatibility_terms or {}),
            "late_same_time_geometry_score": float(selected["geometry"]),
            "late_native_same_time_geometry_score": float(geometry_score),
            "late_same_time_detail_score": float(selected["detail"]),
            "late_native_detail_score": float(native_detail),
        }
        record.observation_improved = True
        record.injected = bool(record.latent_delta_l2 > 0)
        record.lambda_value = 1.0
        record.action_kind = "late_task_observation_latent_dc_same_time_velocity"
        self._previous_endpoint = selected["image"].detach()
        if record.injected:
            self._interventions += 1
            self._last_intervention_step = int(step)
            accepted_score = float(selected["score"])
            register = getattr(self.consistency_energy, "register_realized_intervention", None)
            if callable(register):
                register(
                    step_one_based=step + 1,
                    observation_score=accepted_score,
                    terms=selected["terms"],
                )
        self.records.append(record)
        return callback_kwargs

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        del timestep
        candidate = self._is_candidate(step)
        record = FlowLatentProximalRecord(
            step=int(step),
            tau=float(step / max(self.num_steps - 1, 1)),
            candidate=candidate,
            operator=self.observation_metric,
            operator_is_proxy=bool(getattr(self.consistency_energy, "operator_is_proxy", False)),
            operator_is_learned=bool(
                getattr(self.consistency_energy, "operator_is_learned", False)
            ),
            update_mode=self.update_mode,
            control_phase="late_latent_proximal",
            action_kind="none",
            observation_metric=self.observation_metric,
            search_mode=self.search_mode,
            endpoint_optimizer=self.endpoint_optimizer,
            optimizer_minimum_steps=self.optimizer_minimum_steps,
            optimizer_plateau_relative_tolerance=self.optimizer_plateau_relative_tolerance,
            optimizer_plateau_patience=self.optimizer_plateau_patience,
            stability_policy="same_time_velocity_reestimated_no_lookahead",
            propagated_pareto_epsilon=self.pareto_epsilon_absolute,
            acceptance_mode="same_time_velocity_reestimated_epsilon_pareto",
        )
        record.checkpoint_local_independent = True
        record.lazy_minimum_certificate = True
        record.checkpoint_scale_multiplier = self._checkpoint_scale_multiplier(int(step))
        if not candidate:
            record.rejection_reason = "not_checkpoint"
            self.records.append(record)
            return callback_kwargs
        latents = callback_kwargs["latents"]
        if self._adapter is None:
            self._adapter = self.adapter_factory(pipeline, self.height, self.width)
        state = self.flow_observer.state_for_callback(step)
        record.sigma_current = float(state.current_sigma)
        record.sigma_next = float(state.next_sigma)
        record.data_coefficient = max(0.0, 1.0 - state.next_sigma)
        record.native_step_l2 = float(tensor_rms(state.native_delta).item())
        endpoint_latents, forwards = self._same_time_endpoint(latents, state)
        record.prior_probe_forwards += forwards
        record.same_time_native_velocity_reestimated = True
        current = self._adapter.decode(endpoint_latents).float()
        record.vae_decodes = 1
        for energy in (self.consistency_energy, self.geometry_energy):
            setter = getattr(energy, "set_native_reference", None)
            if callable(setter):
                setter(current)
            set_step = getattr(energy, "set_step", None)
            if callable(set_step):
                set_step(step + 1)
        observation_score, terms = self._observation_evaluation(current)
        geometry_score = self._geometry_score(current)
        record.observation_score = float(observation_score)
        record.compatibility_terms = {**terms, "late_native_geometry_score": float(geometry_score)}
        observation_target = observation_score * (1.0 - self.relative_reduction)
        current_minimum_improvement = observation_score * self.current_minimum_relative_improvement
        record.observation_target_relative_reduction = float(self.relative_reduction)
        record.current_minimum_relative_improvement = float(
            self.current_minimum_relative_improvement
        )
        record.observation_target_score = float(observation_target)
        record.current_minimum_improvement = float(current_minimum_improvement)
        observation_satisfied = getattr(self.consistency_energy, "observation_satisfied", None)
        if callable(observation_satisfied) and observation_satisfied(observation_score):
            record.observation_improved = False
            record.rejection_reason = "observation_within_uncertainty"
            self.records.append(record)
            return callback_kwargs
        record.rebound_relative_threshold = None
        record.rebound_reference_score = None
        record.rebound_triggered = None
        stable_weight = torch.ones_like(current, dtype=torch.float32)
        selected_delta, selected_image, selected_error = self._optimize_endpoint(
            endpoint_latents,
            current,
            stable_weight,
            observation_target,
            record,
            minimum_improvement_override=current_minimum_improvement,
        )
        if selected_delta is None or selected_image is None or selected_error is None:
            record.observation_improved = False
            if record.rejection_reason is None:
                record.rejection_reason = "no_realized_improvement"
            self.records.append(record)
            return callback_kwargs
        record.endpoint_delta_l2 = float(tensor_rms(selected_delta).item())
        return self._same_time_transaction(
            step=int(step),
            latents=latents,
            state=state,
            endpoint_latents=endpoint_latents,
            current=current,
            observation_score=float(observation_score),
            geometry_score=float(geometry_score),
            current_minimum_improvement=float(current_minimum_improvement),
            selected_delta=selected_delta,
            selected_error=float(selected_error),
            record=record,
            callback_kwargs=callback_kwargs,
        )


class RestoreSteerController:
    """Keep the base controller unchanged except at owned late checkpoints."""

    def __init__(self, base_callback, late_callback, late_steps: tuple[int, ...]) -> None:
        self.base_callback = base_callback
        self.late_callback = late_callback
        self._late_indices = {int(step) - 1 for step in late_steps}

    @property
    def records(self):
        records = list(self.base_callback.records) + list(self.late_callback.records)
        return sorted(records, key=lambda record: int(record.step))

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        if int(step) in self._late_indices:
            result = self.late_callback(pipeline, step, timestep, callback_kwargs)
            return result
        return self.base_callback(pipeline, step, timestep, callback_kwargs)

    def __getattr__(self, name: str):
        return getattr(self.base_callback, name)
