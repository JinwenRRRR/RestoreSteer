"""RouteCal and StructAlign share the proposal, gating and realization machinery."""

from __future__ import annotations

import torch

from .chroma_guard import (
    flat_chroma_innovation_certificate,
    select_gain_retained_flat_chroma_candidate,
)
from .endpoints import same_noise_live_latents
from .flow_prior import tensor_rms
from .geometry import Geometry
from .ownership import ownership_corrected_live_latents, target_residual_response_certificates
from .realization import Realization
from .records import StructureTransportRecord
from .second_alignment import dynamic_second_structure_transaction_certificate
from .structure_gate import observation_anchored_second_structure_certificate


class AlignmentController(Geometry, Realization):
    def __init__(
        self, *, schedule, task, width, height, observation, joint, local, layout, observer, adapter
    ):
        self.energy = joint
        self.warp_energy = local
        self._endpoint_projector = joint
        self.three_stage_hybrid_steps = schedule.phases
        self._three_stage_baseline_energy = joint
        self._three_stage_baseline_warp_energy = local
        self._three_stage_baseline_projector = joint
        self.warp_max_fold_fraction = 0.0
        self.warp_svf_integration_steps = 5
        self.warp_svf_residual_fraction = 0.25
        self.warp_similarity_max_rotation_degrees = 3.0
        self.warp_similarity_max_log_scale = 0.04
        self.warp_svf_kinetic_weight = 0.02
        self.warp_svf_residual_max_displacement = 0.0
        self.warp_sampling_support_weight = 0.0
        self.warp_sampling_support_feather_pixels = 4.0
        self._warp_svf_accepted_interventions = 0
        self.warp_line_search_scales = (0.125, 0.25, 0.5, 0.75, 1.0)
        self.warp_line_search_gain_retention = 0.8
        self.warp_total_max_displacement = 0.0
        self.dynamic_gate_energy = layout
        self.dynamic_absolute_error_threshold = 0.15
        self.height = height
        self.width = width
        self.num_steps = schedule.steps
        self.flow_observer = observer
        self._candidate_indices = {s - 1 for s in schedule.checkpoints}
        self.beta = 4.0
        self.warp_grid_long_side = 12
        self.warp_steps = 16
        self.warp_lr = 0.08
        self.similarity_svf_score_epsilon_absolute = 0.0
        self.similarity_svf_score_epsilon_relative = 0.0
        self.similarity_svf_acceptance_margin_absolute = 0.0
        self.similarity_svf_acceptance_margin_relative = 0.0
        self.warp_max_displacement = 32.0
        self.minimum_improvement = 0.002
        self.latent_scales = (0.25, 0.5, 0.75, 1.0)
        self.residual_steps = 3
        self.residual_lr = 0.02
        self.residual_regularization = 0.05
        self.residual_appearance = 0.05
        self.residual_max_rms = 0.04
        self.residual_spatial_factor = 4
        self.max_endpoint_delta_rms = 0.5
        self.max_native_transport_ratio = 2.0
        self.scheduler_consistent_clean_estimate_write = True
        self.same_noise_flat_chroma_transport_scales = (0.0, 0.5, 1.0)
        self.same_noise_flat_chroma_observation_gain_retention = 0.8
        self.same_noise_flat_chroma_gaussian_kernel = 9
        self.same_noise_flat_chroma_gaussian_sigma = 2.0
        self.same_noise_flat_chroma_statistics_kernel = 9
        self.same_noise_observation_ownership_strengths = (
            (0.0, 1.0) if schedule.align else (0.0, 0.5, 1.0)
        )
        self.same_noise_iterative_target_residual_strengths = (
            (0.0, 1.0) if schedule.align else (0.0, 0.5, 1.0)
        )
        self.same_noise_observation_ownership_max_endpoint_rms = 0.08
        self.same_noise_observation_ownership_observation_absolute_tolerance = 0.0
        self._same_noise_observation_ownership_observation = (
            observation.detach() if schedule.align else None
        )
        self.same_noise_intent_completion_gain_retention = 0.8
        self.same_noise_dynamic_second_structure_then_corrector = schedule.align
        self.same_noise_trajectory_introduced_noise_corrector = schedule.align
        self.same_noise_prewarp_observation_second_structure_gate = schedule.align
        self.same_noise_adaptive_middle_window = schedule.adaptive
        self.same_noise_primary_structure_gate_task = task
        self.same_noise_primary_structure_gate_analysis_long_side = 256
        self.same_noise_dynamic_second_structure_artifact_minimum_excess_rms = 0.004
        self.same_noise_dynamic_second_structure_artifact_minimum_reduction_ratio = 0.1
        self.same_noise_dynamic_second_structure_artifact_coherent_edge_threshold = 0.65
        self.same_noise_dynamic_second_structure_geometry_maximum_phase = 0.9
        self.same_noise_dynamic_second_structure_geometry_minimum_support_fraction = 0.01
        self.same_noise_dynamic_second_structure_transaction_minimum_edge_retention = 0.95
        self.same_noise_dynamic_second_structure_transaction_maximum_edge_spread_ratio = 1.5
        self.same_noise_dynamic_second_structure_transaction_artifact_nonregression = False
        self.same_noise_dynamic_second_structure_transaction_maximum_artifact_increase_rms = 0.004
        self.same_noise_dynamic_second_structure_transaction_minimum_target_reduction_ratio = 0.05
        self.same_noise_dynamic_second_structure_transaction_minimum_phase_gain = 0.01
        self._same_noise_iterative_step15_applied_endpoint_rms = None
        self._predictor_full_intent = None
        self._predictor_applied_intent = None
        self._predictor_realization_error = None
        self._predictor_gain = None
        self._same_noise_predictor_owner_step = None
        self._same_noise_adaptive_second_committed = False
        self._same_noise_adaptive_middle_completed = False
        self.same_noise_observation_target_residual_minimum_target_reduction = 1e-05
        self.same_noise_observation_target_residual_minimum_response_cosine = 0.2
        self.same_noise_observation_target_residual_maximum_orthogonal_ratio = 0.95
        self.persistent_realization_debt = True
        self.realization_debt_clear_ratio = 0.8
        self.max_interventions = schedule.budget
        self.cooldown_steps = 8
        self.drift_absolute_margin = 0.003
        self.drift_relative_margin = 0.05
        self.force_refinement_interventions = schedule.budget - 1
        self.intervention_strength_decay = 0.75
        self.phase_boundaries = (0.3, 0.5)
        self.phase_limits = schedule.limits
        self.adapter_factory = adapter
        self._adapter = None
        self.records = []
        self._interventions = 0
        self._last_intervention_step = None
        self._best_observation_score = None
        self._best_dynamic_gate_score = None
        self._realization_debt_active = False
        self._realization_debt_target_score = None
        self._phase_interventions = {"early": 0, "middle": 0, "late": 0}

    def _activate_three_stage_hybrid_policy(self, one_based_step: int) -> str | None:
        early_step, middle_step, late_step = self.three_stage_hybrid_steps
        self.energy = self._three_stage_baseline_energy
        self.consistency_energy = self._three_stage_baseline_energy
        self.warp_energy = self._three_stage_baseline_warp_energy
        self._endpoint_projector = self._three_stage_baseline_projector
        self.scheduler_consistent_clean_estimate_write = False
        self.persistent_realization_debt = False
        policy = "native_recovery"
        if one_based_step == early_step:
            policy = "dynamic_pyramid_hard"
        elif (
            self.same_noise_adaptive_middle_window
            and middle_step <= one_based_step < late_step
            and (not self._same_noise_adaptive_middle_completed)
            or one_based_step == middle_step
            or one_based_step == middle_step + 1
            or (
                self.same_noise_dynamic_second_structure_then_corrector
                and one_based_step == middle_step + 2
            )
        ):
            policy = "fixedlayout_debt_same_noise"
            self.scheduler_consistent_clean_estimate_write = True
            self.persistent_realization_debt = True
        elif one_based_step >= late_step:
            return "native_recovery"
        return policy

    def _three_stage_effective_intervention_index(self, policy: str | None) -> int:
        return self._interventions

    @property
    def endpoint_projector(self):
        return self._endpoint_projector

    @endpoint_projector.setter
    def endpoint_projector(self, value) -> None:
        self._endpoint_projector = value

    def _phase_for_step(self, step: int) -> tuple[str, int]:
        progress = float(step + 1) / max(self.num_steps, 1)
        if progress <= self.phase_boundaries[0]:
            return ("early", self.phase_limits[0])
        if progress <= self.phase_boundaries[1]:
            return ("middle", self.phase_limits[1])
        return ("late", self.phase_limits[2])

    def _verify_alignment(self, nominal, target, candidate, trigger):
        return dynamic_second_structure_transaction_certificate(
            nominal,
            target,
            candidate,
            trigger=trigger,
            gaussian_kernel=self.same_noise_flat_chroma_gaussian_kernel,
            gaussian_sigma=self.same_noise_flat_chroma_gaussian_sigma,
            statistics_kernel=self.same_noise_flat_chroma_statistics_kernel,
            artifact_minimum_excess_rms=self.same_noise_dynamic_second_structure_artifact_minimum_excess_rms,
            artifact_minimum_reduction_ratio=self.same_noise_dynamic_second_structure_artifact_minimum_reduction_ratio,
            artifact_minimum_edge_retention=self.same_noise_dynamic_second_structure_transaction_minimum_edge_retention,
            artifact_coherent_edge_threshold=self.same_noise_dynamic_second_structure_artifact_coherent_edge_threshold,
            artifact_maximum_edge_spread_ratio=self.same_noise_dynamic_second_structure_transaction_maximum_edge_spread_ratio,
            artifact_nonregression_required=self.same_noise_dynamic_second_structure_transaction_artifact_nonregression,
            artifact_maximum_increase_rms=self.same_noise_dynamic_second_structure_transaction_maximum_artifact_increase_rms,
            geometry_minimum_target_reduction_ratio=self.same_noise_dynamic_second_structure_transaction_minimum_target_reduction_ratio,
            geometry_minimum_phase_gain=self.same_noise_dynamic_second_structure_transaction_minimum_phase_gain,
            minimum_response_cosine=self.same_noise_observation_target_residual_minimum_response_cosine,
            maximum_orthogonal_ratio=self.same_noise_observation_target_residual_maximum_orthogonal_ratio,
        )

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        del timestep
        if step + 1 >= self.three_stage_hybrid_steps[2]:
            self.records.append(
                StructureTransportRecord(
                    step=int(step),
                    tau=float(step / max(self.num_steps - 1, 1)),
                    candidate=False,
                    rejection_reason="not_checkpoint",
                )
            )
            return callback_kwargs
        self._active_callback_step = int(step)
        one_based_step = int(step) + 1
        # Checkpoints are one-based in the paper. Diffusers callbacks start at zero.
        middle_structure_step = self.three_stage_hybrid_steps[1]
        second_structure_step = middle_structure_step + 1
        structure_corrector_step = middle_structure_step + 2
        adaptive_middle_window_active = bool(
            self.same_noise_adaptive_middle_window
            and middle_structure_step <= one_based_step < self.three_stage_hybrid_steps[-1]
        )
        prewarp_dynamic_second_structure_gate = None
        # A rejected retry must not replace the last committed structure owner.
        adaptive_owner_at_entry = self._same_noise_predictor_owner_step
        adaptive_contract_at_entry = (
            self._predictor_full_intent,
            self._predictor_applied_intent,
            self._predictor_realization_error,
            self._predictor_gain,
            self._same_noise_predictor_owner_step,
            self._same_noise_adaptive_second_committed,
        )

        def rollback_uncommitted_adaptive_contract() -> None:
            """Restore the entry contract when a provisional write is rejected."""
            if not self.same_noise_adaptive_middle_window:
                return
            if self._same_noise_predictor_owner_step != one_based_step:
                return
            (
                self._predictor_full_intent,
                self._predictor_applied_intent,
                self._predictor_realization_error,
                self._predictor_gain,
                self._same_noise_predictor_owner_step,
                self._same_noise_adaptive_second_committed,
            ) = adaptive_contract_at_entry

        adaptive_primary_step = bool(
            adaptive_middle_window_active
            and (not self._same_noise_adaptive_middle_completed)
            and (adaptive_owner_at_entry is None)
            and (one_based_step <= self.three_stage_hybrid_steps[-1] - 3)
        )
        adaptive_second_step = bool(
            adaptive_middle_window_active
            and (not self._same_noise_adaptive_middle_completed)
            and (adaptive_owner_at_entry is not None)
            and (not self._same_noise_adaptive_second_committed)
            and (one_based_step == adaptive_owner_at_entry + 1)
        )
        adaptive_corrector_step = bool(
            adaptive_middle_window_active
            and (not self._same_noise_adaptive_middle_completed)
            and (adaptive_owner_at_entry is not None)
            and self._same_noise_adaptive_second_committed
            and (one_based_step == adaptive_owner_at_entry + 1)
        )
        dynamic_second_step_active = bool(
            adaptive_second_step
            if self.same_noise_adaptive_middle_window
            else one_based_step == second_structure_step
        )
        three_stage_policy = self._activate_three_stage_hybrid_policy(one_based_step)
        self._active_correspondence_flow = None
        self._active_correspondence_translation_pixels = None
        self._active_dense_transport_proposal = None
        self._active_global_similarity_flow = None
        self._active_local_residual_flow = None
        checkpoint = step in self._candidate_indices
        if (
            checkpoint
            and adaptive_middle_window_active
            and (not (adaptive_primary_step or adaptive_second_step or adaptive_corrector_step))
        ):
            checkpoint = False
        phase, phase_limit = self._phase_for_step(step)
        phase_count = self._phase_interventions[phase]
        resolved_projector = self.endpoint_projector
        while getattr(resolved_projector, "global_energy", None) is not None:
            resolved_projector = resolved_projector.global_energy
        record = StructureTransportRecord(
            step=int(step),
            tau=float(step / max(self.num_steps - 1, 1)),
            candidate=checkpoint,
            intervention_phase=phase,
            intervention_index=self._interventions + 1,
            three_stage_hybrid_policy=three_stage_policy,
        )
        if not checkpoint:
            record.rejection_reason = "not_checkpoint"
            self.records.append(record)
            return callback_kwargs
        if self._interventions >= self.max_interventions:
            record.rejection_reason = "intervention_budget"
            self.records.append(record)
            return callback_kwargs
        if phase_limit is not None and phase_count >= phase_limit:
            record.rejection_reason = "phase_intervention_budget"
            self.records.append(record)
            return callback_kwargs
        if self._last_intervention_step is not None:
            elapsed = step - self._last_intervention_step
            adjacent_iterative_middle_refinement = bool(
                one_based_step == self.three_stage_hybrid_steps[1] + 1
                and self._last_intervention_step == step - 1
            )
            if self.same_noise_dynamic_second_structure_then_corrector:
                adjacent_iterative_middle_refinement = bool(
                    adjacent_iterative_middle_refinement
                    or (
                        self.same_noise_adaptive_middle_window
                        and adaptive_owner_at_entry is not None
                        and (one_based_step == adaptive_owner_at_entry + 1)
                    )
                    or (
                        not self.same_noise_adaptive_middle_window
                        and one_based_step == middle_structure_step + 2
                        and (self._last_intervention_step in {step - 1, step - 2})
                    )
                )
            if elapsed < self.cooldown_steps and (not adjacent_iterative_middle_refinement):
                record.rejection_reason = "cooldown"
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
        endpoint = latents - state.next_sigma * state.model_output.to(latents)
        current = self._adapter.decode(endpoint).float()
        record.vae_decodes += 1
        if self.same_noise_prewarp_observation_second_structure_gate and dynamic_second_step_active:
            observation = self._same_noise_observation_ownership_observation
            if observation is None:
                raise RuntimeError("pre-warp second-structure gate lost its observation")
            prewarp_dynamic_second_structure_gate, gate_debug = (
                observation_anchored_second_structure_certificate(
                    current,
                    observation.to(current),
                    task=self.same_noise_primary_structure_gate_task,
                    analysis_long_side=self.same_noise_primary_structure_gate_analysis_long_side,
                    maximum_phase=self.same_noise_dynamic_second_structure_geometry_maximum_phase,
                    minimum_support_fraction=self.same_noise_dynamic_second_structure_geometry_minimum_support_fraction,
                )
            )
            gate = prewarp_dynamic_second_structure_gate
            record.same_noise_dynamic_second_structure_required = bool(gate["required"])
            record.same_noise_dynamic_second_structure_gate_reason = str(gate["reason"])
            if not bool(gate["required"]):
                if (
                    self._same_noise_predictor_owner_step is None
                    and self._predictor_realization_error is None
                ):
                    record.injected = False
                    record.action_kind = "second_structure_gate_identity_without_prior_write"
                    record.rejection_reason = "second_structure_not_required_no_owner_contract"
                    self.records.append(record)
                    return callback_kwargs
                return self._complete_trajectory_introduced_noise_corrector(
                    latents, state, record, callback_kwargs, step=int(step), phase=phase
                )
        if self.same_noise_trajectory_introduced_noise_corrector and adaptive_corrector_step:
            return self._complete_trajectory_introduced_noise_corrector(
                latents, state, record, callback_kwargs, step=int(step), phase=phase
            )
        local_warp_active = True
        effective_intervention_index = self._three_stage_effective_intervention_index(
            three_stage_policy
        )
        set_control_step = getattr(self.energy, "set_control_step", None)
        if callable(set_control_step):
            set_control_step(one_based_step)
        set_intervention_index = getattr(self.energy, "set_intervention_index", None)
        if callable(set_intervention_index):
            set_intervention_index(effective_intervention_index)
        set_native_reference = getattr(self.energy, "set_native_reference", None)
        if callable(set_native_reference):
            set_native_reference(current)
        nominal = self.energy.evaluate(current)
        record.observation_score = float(nominal.score.item())
        dynamic_gate_score = float(record.observation_score)
        set_gate_reference = getattr(self.dynamic_gate_energy, "set_native_reference", None)
        if callable(set_gate_reference):
            set_gate_reference(current)
        gate_result = self.dynamic_gate_energy.evaluate(current)
        dynamic_gate_score = float(gate_result.score.item())
        local_nominal = self.warp_energy.evaluate(current)
        record.local_observation_score = float(local_nominal.score.item())
        force_refinement_active = bool(
            self.force_refinement_interventions > 0
            and self._interventions > 0
            and (
                self._interventions
                < min(self.force_refinement_interventions, self.max_interventions)
            )
        )
        realization_debt_forces_checkpoint = bool(
            self.persistent_realization_debt and self._realization_debt_active
        )
        if (
            self._best_dynamic_gate_score is not None
            and (not force_refinement_active)
            and (not realization_debt_forces_checkpoint)
        ):
            reference = float(self._best_dynamic_gate_score)
            required_drift = max(
                self.drift_absolute_margin, self.drift_relative_margin * max(reference, 1e-12)
            )
            observed_drift = dynamic_gate_score - reference
            absolute_triggered = bool(dynamic_gate_score >= self.dynamic_absolute_error_threshold)
            if observed_drift < required_drift and (not absolute_triggered):
                self._best_dynamic_gate_score = min(reference, dynamic_gate_score)
                record.rejection_reason = "structure_drift_below_margin"
                self.records.append(record)
                return callback_kwargs
        warped, warp_flow, warp_score = self._optimize_warp(current, record)
        record.local_warp_improved = bool(
            warp_score
            <= float(record.local_observation_score)
            - self._warp_acceptance_margin(record, float(record.local_observation_score))
        )
        joint_target = warped
        raw_joint_target = self.endpoint_projector.project_endpoint(warped)
        record.global_projection_applied = True
        raw_joint_result = self.energy.evaluate(raw_joint_target)
        joint_target, raw_joint_result = self._select_global_projection_amplitude(
            warped, raw_joint_target, record
        )
        joint_target_result = self.energy.evaluate(joint_target)
        record.joint_target_score = float(joint_target_result.score.item())
        hard_diagnostics = getattr(self.endpoint_projector, "hard_projection_diagnostics", None)
        if callable(hard_diagnostics):
            hard_diagnostics()
        if record.joint_target_score > record.observation_score - self.minimum_improvement:
            record.rejection_reason = "no_joint_target_improvement"
            self.records.append(record)
            return callback_kwargs
        selected_delta, selected_image, selected_score = self._realize_latent_update(
            endpoint, current, joint_target, record
        )
        if selected_delta is None or selected_image is None or selected_score is None:
            record.rejection_reason = "no_post_vae_improvement"
            self.records.append(record)
            return callback_kwargs
        selected_delta, selected_image, selected_score = (
            selected_delta,
            selected_image,
            float(selected_score),
        )
        if selected_score > record.observation_score - self._warp_acceptance_margin(
            record, float(record.observation_score)
        ):
            record.rejection_reason = "no_post_vae_improvement"
            self.records.append(record)
            return callback_kwargs
        record.proposal_observation_score = float(selected_score)
        # Preserve the original evaluation order for stateful observation models.
        self.energy.evaluate(selected_image)
        dynamic_second_structure_required = (
            bool(prewarp_dynamic_second_structure_gate["required"])
            if prewarp_dynamic_second_structure_gate is not None
            else True
        )
        dynamic_second_structure_gate = prewarp_dynamic_second_structure_gate
        record.endpoint_delta_l2 = float(tensor_rms(selected_delta).item())
        strength_scale = self.intervention_strength_decay**self._interventions
        coefficient = record.data_coefficient * self.beta * strength_scale
        proposed_time_rms = coefficient * record.endpoint_delta_l2
        active_native_ratio = self.max_native_transport_ratio
        maximum_time_rms = active_native_ratio * record.native_step_l2
        if proposed_time_rms > maximum_time_rms:
            coefficient *= maximum_time_rms / max(proposed_time_rms, 1e-12)
        transport_reference_score = float(record.observation_score)
        same_noise_clean_estimate_active = bool(self.scheduler_consistent_clean_estimate_write)
        selected_same_noise_observation_target_residual_live_correction = None
        same_noise_predictor_completion_terminal = False
        exact_coefficient = min(float(record.data_coefficient), coefficient)
        adaptive_endpoint_scales: tuple[float, ...] = ()
        adaptive_policy = getattr(
            self.endpoint_projector, "adaptive_transport_endpoint_scales", None
        )
        full_global_transition = bool(
            not record.global_projection_line_search_applied
            or record.global_projection_scale >= 1.0 - 1e-08
        )
        projector_full_commit_required = bool(
            getattr(self.endpoint_projector, "requires_full_endpoint_commit", False)
        )
        if callable(adaptive_policy) and full_global_transition:
            adaptive_endpoint_scales = tuple(
                (
                    float(value)
                    for value in adaptive_policy(
                        step_one_based=step + 1,
                        num_steps=self.num_steps,
                        current_score=float(record.observation_score),
                        full_realization_score=float(selected_score),
                    )
                    if 0.0 < float(value) <= 1.0
                )
            )
        raw_candidate_coefficients = {
            coefficient,
            0.75 * coefficient,
            0.5 * coefficient,
            0.25 * coefficient,
            exact_coefficient,
            *(
                float(record.data_coefficient) * endpoint_scale
                for endpoint_scale in adaptive_endpoint_scales
            ),
        }
        if projector_full_commit_required:
            raw_candidate_coefficients = {1.0}
        if same_noise_clean_estimate_active:
            raw_candidate_coefficients = {
                float(record.data_coefficient) * scale
                for scale in self.same_noise_flat_chroma_transport_scales
            }
        if (
            self.same_noise_dynamic_second_structure_then_corrector
            and dynamic_second_step_active
            and (not dynamic_second_structure_required)
        ):
            raw_candidate_coefficients = set()
        if self.same_noise_adaptive_middle_window and adaptive_corrector_step:
            raw_candidate_coefficients = set()
        candidate_coefficients = sorted(raw_candidate_coefficients, reverse=True)
        selected_transport = None
        best_safe_transport = None
        flat_chroma_transport_candidates = []
        same_noise_native_clean_endpoint = None
        same_noise_native_image = None
        same_noise_candidate_live_states: dict[float, torch.Tensor] = {}
        same_noise_candidate_clean_endpoints: dict[float, torch.Tensor] = {}
        if same_noise_clean_estimate_active:
            same_noise_native_clean_endpoint, same_noise_native_image, same_noise_native_result = (
                self._same_time_reestimated_endpoint(
                    latents.detach(), state, record, label="native_reestimated_endpoint"
                )
            )
            transport_reference_score = float(same_noise_native_result.score.item())
            record.same_noise_native_reestimated_score = transport_reference_score
            native_flat_values, _ = flat_chroma_innovation_certificate(
                same_noise_native_image,
                same_noise_native_image,
                gaussian_kernel=self.same_noise_flat_chroma_gaussian_kernel,
                gaussian_sigma=self.same_noise_flat_chroma_gaussian_sigma,
                statistics_kernel=self.same_noise_flat_chroma_statistics_kernel,
            )
        with torch.no_grad():
            for candidate_coefficient in candidate_coefficients:
                if candidate_coefficient <= 0:
                    continue
                candidate_endpoint_scale = candidate_coefficient / max(
                    float(record.data_coefficient), 1e-12
                )
                if same_noise_clean_estimate_active:
                    same_noise_endpoint_scale = float(candidate_coefficient) / max(
                        float(record.data_coefficient), 1e-12
                    )
                    candidate_live = same_noise_live_latents(
                        latents.detach(),
                        same_noise_endpoint_scale * selected_delta.detach(),
                        sigma=float(state.next_sigma),
                    )
                    endpoint_scale_label = f"{same_noise_endpoint_scale:.2f}".replace(".", "p")
                    candidate_clean_endpoint, candidate_image, candidate_result = (
                        self._same_time_reestimated_endpoint(
                            candidate_live,
                            state,
                            record,
                            label=f"candidate_reestimated_endpoint_scale_{endpoint_scale_label}",
                        )
                    )
                    same_noise_candidate_live_states[float(candidate_coefficient)] = (
                        candidate_live.detach()
                    )
                    same_noise_candidate_clean_endpoints[float(candidate_coefficient)] = (
                        candidate_clean_endpoint.detach()
                    )
                    candidate_endpoint_scale = same_noise_endpoint_scale
                else:
                    candidate_image = self._adapter.decode(
                        endpoint.float() + candidate_endpoint_scale * selected_delta.float()
                    ).float()
                    record.vae_decodes += 1
                    candidate_result = self.energy.evaluate(candidate_image)
                candidate_score = float(candidate_result.score.item())
                consensus_detail_safe = True
                flat_chroma_values = None
                if same_noise_clean_estimate_active:
                    if same_noise_native_image is None:
                        raise RuntimeError(
                            "flat-chroma scale guard requires the native same-time endpoint"
                        )
                    flat_chroma_values, _ = flat_chroma_innovation_certificate(
                        same_noise_native_image,
                        candidate_image,
                        gaussian_kernel=self.same_noise_flat_chroma_gaussian_kernel,
                        gaussian_sigma=self.same_noise_flat_chroma_gaussian_sigma,
                        statistics_kernel=self.same_noise_flat_chroma_statistics_kernel,
                    )
                primary_safe = bool(
                    candidate_score <= transport_reference_score - self.minimum_improvement
                )
                safe = bool(primary_safe and consensus_detail_safe)
                candidate_transport = (
                    candidate_coefficient,
                    candidate_endpoint_scale,
                    candidate_image,
                    candidate_result,
                )
                selection_score = candidate_score
                if safe and (
                    best_safe_transport is None or selection_score < best_safe_transport[4]
                ):
                    best_safe_transport = candidate_transport + (selection_score,)
                if flat_chroma_values is not None:
                    flat_chroma_trial = {
                        "transport": candidate_transport,
                        "observation_score": candidate_score,
                        "endpoint_scale": candidate_endpoint_scale,
                        "safe": safe,
                        **flat_chroma_values,
                    }
                    if safe:
                        flat_chroma_transport_candidates.append(flat_chroma_trial)
                if selected_transport is None and safe:
                    selected_transport = candidate_transport
        # During adaptive retries, check each proposed scale before selection.
        # Falling back to an uncertified proposal here changes the trajectory.
        candidatewise_transaction = False
        if same_noise_clean_estimate_active and flat_chroma_transport_candidates:
            candidatewise_transaction = bool(
                self.same_noise_adaptive_middle_window
                and dynamic_second_step_active
                and dynamic_second_structure_required
                and (dynamic_second_structure_gate is not None)
            )
            if candidatewise_transaction:
                certified_flat_candidates = []
                for flat_candidate in flat_chroma_transport_candidates:
                    if float(flat_candidate["endpoint_scale"]) <= 0.0:
                        continue
                    certificate = self._verify_alignment(
                        same_noise_native_image,
                        selected_image,
                        flat_candidate["transport"][2],
                        trigger=dynamic_second_structure_gate,
                    )
                    if bool(certificate["accepted"]):
                        certified_flat_candidates.append(flat_candidate)
                flat_chroma_transport_candidates = certified_flat_candidates
            if candidatewise_transaction and flat_chroma_transport_candidates:
                selected_flat_chroma = min(
                    flat_chroma_transport_candidates,
                    key=lambda candidate: float(candidate["endpoint_scale"]),
                )
            elif flat_chroma_transport_candidates:
                selected_flat_chroma, _, _ = select_gain_retained_flat_chroma_candidate(
                    flat_chroma_transport_candidates,
                    reference_score=float(transport_reference_score),
                    gain_retention=self.same_noise_flat_chroma_observation_gain_retention,
                )
            else:
                selected_flat_chroma = None
            if selected_flat_chroma is None:
                selected_transport = None
            else:
                selected_transport = selected_flat_chroma["transport"]
        if (
            selected_transport is None
            and best_safe_transport is not None
            and (not candidatewise_transaction)
        ):
            selected_transport = best_safe_transport[:4]
        if (
            self.same_noise_dynamic_second_structure_then_corrector
            and (
                self.same_noise_adaptive_middle_window
                and (adaptive_second_step or adaptive_corrector_step)
                or (
                    not self.same_noise_adaptive_middle_window
                    and one_based_step in {second_structure_step, structure_corrector_step}
                )
            )
        ) and selected_transport is None:
            if same_noise_native_image is None or same_noise_native_result is None:
                raise RuntimeError("predictor-corrector requires the native same-time endpoint")
            selected_transport = (0.0, 0.0, same_noise_native_image, same_noise_native_result)
        if selected_transport is None:
            record.rejection_reason = (
                "full_structural_rebase_realization_not_improved"
                if projector_full_commit_required
                else "no_joint_transport_improvement"
            )
            rollback_uncommitted_adaptive_contract()
            self.records.append(record)
            return callback_kwargs
        coefficient, endpoint_scale, injected_image, injected_result = selected_transport
        if (
            same_noise_clean_estimate_active
            and (
                not (
                    self.same_noise_dynamic_second_structure_then_corrector
                    and dynamic_second_step_active
                    and (abs(float(coefficient)) <= 1e-12)
                )
            )
            and (
                self.same_noise_adaptive_middle_window
                and (adaptive_primary_step or adaptive_second_step)
                or (
                    not self.same_noise_adaptive_middle_window
                    and one_based_step == middle_structure_step
                )
                or (
                    not self.same_noise_adaptive_middle_window
                    and one_based_step == second_structure_step
                )
            )
        ):
            observation = self._same_noise_observation_ownership_observation
            if same_noise_native_image is None:
                raise RuntimeError(
                    "observation target residual requires the native same-time image"
                )
            baseline_live = same_noise_candidate_live_states.get(float(coefficient))
            baseline_clean_endpoint = same_noise_candidate_clean_endpoints.get(float(coefficient))
            if baseline_live is None or baseline_clean_endpoint is None:
                raise RuntimeError("selected same-noise candidate was not cached")
            baseline_image = injected_image
            target_image = selected_image.detach()
            selected_predictor_residual_strength = 0.0
            selected_predictor_realized_endpoint = baseline_clean_endpoint
            endpoint_correction = self._adapter.cycle_compensated_delta(
                baseline_image, target_image, output_dtype=baseline_clean_endpoint.dtype
            ).float()
            record.vae_encodes += 2
            endpoint_correction_rms = float(tensor_rms(endpoint_correction).item())
            if endpoint_correction_rms > self.same_noise_observation_ownership_max_endpoint_rms:
                endpoint_correction = endpoint_correction * (
                    self.same_noise_observation_ownership_max_endpoint_rms
                    / max(endpoint_correction_rms, 1e-12)
                )
                endpoint_correction_rms = float(tensor_rms(endpoint_correction).item())
            baseline_response = target_residual_response_certificates(
                target_image, baseline_image, baseline_image
            )
            baseline_target_rms = baseline_response["target_residual_rms"]
            baseline_score = float(injected_result.score.item())
            best_target_residual_trial = None
            best_target_residual_key = None
            residual_strengths = self.same_noise_iterative_target_residual_strengths
            if self.same_noise_trajectory_introduced_noise_corrector and dynamic_second_step_active:
                residual_strengths = (0.0,)
            for residual_strength in residual_strengths:
                if residual_strength <= 0.0:
                    continue
                trial_live = ownership_corrected_live_latents(
                    baseline_live,
                    endpoint_correction,
                    sigma=float(state.next_sigma),
                    strength=float(residual_strength),
                )
                trial_clean_endpoint, trial_image, trial_result = (
                    self._same_time_reestimated_endpoint(
                        trial_live,
                        state,
                        record,
                        label="iterative_target_residual"
                        + f"_step_{step + 1:03d}_strength_{float(residual_strength):.2f}".replace(
                            ".", "p"
                        ),
                    )
                )
                trial_structure_rms = None
                response = target_residual_response_certificates(
                    target_image, baseline_image, trial_image
                )
                trial_score = float(trial_result.score.item())
                accepted = bool(
                    response["target_residual_rms"]
                    <= baseline_target_rms
                    - self.same_noise_observation_target_residual_minimum_target_reduction
                    and trial_score
                    <= baseline_score
                    + self.same_noise_observation_ownership_observation_absolute_tolerance
                    and (
                        response["target_response_cosine"]
                        >= self.same_noise_observation_target_residual_minimum_response_cosine
                    )
                    and (
                        response["orthogonal_response_ratio"]
                        <= self.same_noise_observation_target_residual_maximum_orthogonal_ratio
                    )
                )
                record.same_noise_observation_target_residual_trial_count += 1
                trial_key = (
                    response["target_residual_rms"],
                    response["orthogonal_response_ratio"],
                    trial_score,
                    float(residual_strength),
                )
                if accepted and (
                    best_target_residual_key is None or trial_key < best_target_residual_key
                ):
                    best_target_residual_key = trial_key
                    best_target_residual_trial = (
                        float(residual_strength),
                        trial_live,
                        trial_clean_endpoint,
                        trial_image,
                        trial_result,
                        trial_structure_rms,
                        response,
                        trial_score,
                    )
            if best_target_residual_trial is not None:
                (
                    selected_strength,
                    selected_live,
                    selected_clean_endpoint_residual,
                    selected_image_residual,
                    selected_result_residual,
                    selected_structure_rms,
                    selected_response,
                    selected_score_residual,
                ) = best_target_residual_trial
                selected_same_noise_observation_target_residual_live_correction = (
                    selected_live.float() - baseline_live.float()
                )
                injected_image = selected_image_residual
                injected_result = selected_result_residual
                if one_based_step == middle_structure_step:
                    self._same_noise_iterative_step15_applied_endpoint_rms = (
                        endpoint_correction_rms * float(selected_strength)
                    )
                selected_predictor_residual_strength = float(selected_strength)
                selected_predictor_realized_endpoint = selected_clean_endpoint_residual
            elif one_based_step == middle_structure_step:
                self._same_noise_iterative_step15_applied_endpoint_rms = None
            dynamic_second_structure_transaction_accepted = True
            if (
                self.same_noise_dynamic_second_structure_then_corrector
                and dynamic_second_step_active
                and dynamic_second_structure_required
            ):
                if dynamic_second_structure_gate is None:
                    raise RuntimeError(
                        "dynamic second alignment transaction lost its activation certificate"
                    )
                transaction = self._verify_alignment(
                    same_noise_native_image,
                    target_image,
                    injected_image,
                    trigger=dynamic_second_structure_gate,
                )
                dynamic_second_structure_transaction_accepted = bool(transaction["accepted"])
                if not dynamic_second_structure_transaction_accepted:
                    coefficient = 0.0
                    endpoint_scale = 0.0
                    injected_image = same_noise_native_image
                    injected_result = same_noise_native_result
                    selected_predictor_residual_strength = 0.0
                    selected_predictor_realized_endpoint = same_noise_native_clean_endpoint
                    selected_same_noise_observation_target_residual_live_correction = None
            capture_predictor_contract = bool(
                self.same_noise_dynamic_second_structure_then_corrector
                and (
                    self.same_noise_adaptive_middle_window
                    and (adaptive_primary_step or adaptive_second_step)
                    or (
                        not self.same_noise_adaptive_middle_window
                        and one_based_step in {middle_structure_step, second_structure_step}
                    )
                )
                and (
                    not (
                        dynamic_second_step_active
                        and (not dynamic_second_structure_transaction_accepted)
                    )
                )
            )
            if capture_predictor_contract:
                full_intent = selected_delta.detach().float()
                applied_intent = (
                    float(endpoint_scale) * full_intent
                    + float(selected_predictor_residual_strength)
                    * endpoint_correction.detach().float()
                )
                expected_endpoint = (
                    same_noise_native_clean_endpoint.detach().float() + applied_intent
                )
                realized_endpoint = selected_predictor_realized_endpoint.detach().float()
                realization_error = realized_endpoint - expected_endpoint
                self._predictor_full_intent = full_intent.clone()
                self._predictor_applied_intent = applied_intent.clone()
                self._predictor_realization_error = realization_error.clone()
                self._predictor_gain = max(
                    float(same_noise_native_result.score.item())
                    - float(injected_result.score.item()),
                    0.0,
                )
                self._same_noise_predictor_owner_step = int(step + 1)
                if self.same_noise_adaptive_middle_window:
                    self._same_noise_adaptive_second_committed = bool(adaptive_second_step)
                # Match the original diagnostic decode even with image logging disabled.
                self._adapter.decode(expected_endpoint).float()
                record.vae_decodes += 1
        predictor_corrector_due = bool(
            self.same_noise_dynamic_second_structure_then_corrector
            and (
                self.same_noise_adaptive_middle_window
                and (adaptive_second_step or adaptive_corrector_step)
                and (self._same_noise_predictor_owner_step == adaptive_owner_at_entry)
                or (
                    not self.same_noise_adaptive_middle_window
                    and (
                        one_based_step == second_structure_step
                        and self._same_noise_predictor_owner_step == middle_structure_step
                        or (
                            one_based_step == structure_corrector_step
                            and self._same_noise_predictor_owner_step == second_structure_step
                        )
                    )
                )
            )
        )
        predictor_contract_missing = bool(
            self.same_noise_dynamic_second_structure_then_corrector
            and same_noise_clean_estimate_active
            and (
                adaptive_corrector_step
                if self.same_noise_adaptive_middle_window
                else one_based_step == structure_corrector_step
            )
            and (not predictor_corrector_due)
        )
        if predictor_contract_missing:
            coefficient = 0.0
            endpoint_scale = 0.0
            injected_image = same_noise_native_image
            injected_result = same_noise_native_result
            same_noise_predictor_completion_terminal = True
        elif (
            self.same_noise_dynamic_second_structure_then_corrector
            and same_noise_clean_estimate_active
            and predictor_corrector_due
        ):
            return self._complete_trajectory_introduced_noise_corrector(
                latents, state, record, callback_kwargs, step=int(step), phase=phase
            )
        record.transport_coefficient = float(coefficient)
        record.injected_observation_score = float(injected_result.score.item())
        required_realized_gain_retention = getattr(
            self.endpoint_projector, "required_realized_gain_retention", None
        )
        if required_realized_gain_retention is not None:
            proposal_score = float(selected_score)
            nominal_score = float(record.observation_score)
            ideal_gain = max(0.0, nominal_score - proposal_score)
            realized_gain = max(0.0, nominal_score - record.injected_observation_score)
            required_retention = float(required_realized_gain_retention)
            required_gain = max(self.minimum_improvement, required_retention * ideal_gain)
            if ideal_gain <= self.minimum_improvement or realized_gain < required_gain:
                record.rejection_reason = "insufficient_realized_hard_gain_retention"
                rollback_uncommitted_adaptive_contract()
                self.records.append(record)
                return callback_kwargs
        if bool(getattr(self.endpoint_projector, "require_realized_proposal_gain", False)):
            proposal_score = float(selected_score)
            realization_tolerance = max(self.minimum_improvement, 0.02 * abs(proposal_score))
            if record.injected_observation_score > proposal_score + realization_tolerance:
                record.rejection_reason = "realization_worse_than_hard_proposal"
                rollback_uncommitted_adaptive_contract()
                self.records.append(record)
                return callback_kwargs
        # Commit only the update whose re-estimated endpoint passed the gates.
        time_delta = coefficient * selected_delta.to(latents)
        if selected_same_noise_observation_target_residual_live_correction is not None:
            time_delta = (
                time_delta
                + selected_same_noise_observation_target_residual_live_correction.to(time_delta)
            )
        record.time_aligned_delta_l2 = float(tensor_rms(time_delta).item())
        record.latent_delta_l2 = record.time_aligned_delta_l2
        if record.injected_observation_score > transport_reference_score - self.minimum_improvement:
            record.rejection_reason = "no_transport_scaled_improvement"
            self._best_observation_score = min(
                self._best_observation_score
                if self._best_observation_score is not None
                else float("inf"),
                float(record.observation_score),
            )
            self._best_dynamic_gate_score = min(
                self._best_dynamic_gate_score
                if self._best_dynamic_gate_score is not None
                else float("inf"),
                dynamic_gate_score,
            )
            rollback_uncommitted_adaptive_contract()
            self.records.append(record)
            return callback_kwargs
        callback_kwargs["latents"] = latents + time_delta
        record.injected = bool(record.latent_delta_l2 > 0)
        if (
            self.persistent_realization_debt
            and same_noise_clean_estimate_active
            and record.injected
            and (record.same_noise_native_reestimated_score is not None)
            and (record.injected_observation_score is not None)
        ):
            native_score = float(record.same_noise_native_reestimated_score)
            target_score = float(selected_score)
            if self._realization_debt_target_score is not None:
                target_score = min(target_score, float(self._realization_debt_target_score))
            realized_score = float(record.injected_observation_score)
            ideal_gain = max(0.0, native_score - target_score)
            realized_gain = max(0.0, native_score - realized_score)
            if ideal_gain <= max(self.minimum_improvement, 1e-12):
                gain_retention = 1.0
            else:
                gain_retention = min(1.0, realized_gain / ideal_gain)
            debt_active = bool(
                ideal_gain > max(self.minimum_improvement, 1e-12)
                and gain_retention < self.realization_debt_clear_ratio
            )
            self._realization_debt_active = debt_active
            self._realization_debt_target_score = target_score if debt_active else None
        if (
            self.same_noise_dynamic_second_structure_then_corrector
            and same_noise_predictor_completion_terminal
        ):
            self._realization_debt_active = False
            self._realization_debt_target_score = None
            self._same_noise_predictor_owner_step = None
            if self.same_noise_adaptive_middle_window:
                self._same_noise_adaptive_middle_completed = True
        effective_local_warp = bool(local_warp_active)
        effective_global_projection = bool(
            not record.global_projection_line_search_applied or record.global_projection_selected
        )
        record.action_kind = (
            "dynamic_global_projection_only"
            if effective_global_projection and (not effective_local_warp)
            else "global_projection_only"
            if effective_global_projection and (not effective_local_warp)
            else "dynamic_global_projection_plus_local_warp"
            if effective_global_projection
            else "global_projection_plus_local_warp"
            if effective_global_projection
            else "dynamic_image_space_structure_warp_plus_latent_residual"
        )
        if record.injected:
            if (
                record.local_warp_improved
                and record.warp_selected_component == "similarity_svf"
                and (record.warp_svf_velocity_rms_pixels > 1e-06)
            ):
                self._warp_svf_accepted_interventions += 1
            observe_realized_endpoint = getattr(self.energy, "observe_realized_endpoint", None)
            if callable(observe_realized_endpoint):
                observe_realized_endpoint(injected_image)
            self._interventions += 1
            self._last_intervention_step = int(step)
            self._phase_interventions[phase] += 1
            self._best_observation_score = min(
                self._best_observation_score
                if self._best_observation_score is not None
                else float("inf"),
                float(record.injected_observation_score),
            )
            injected_gate_result = self.dynamic_gate_energy.evaluate(injected_image)
            injected_gate_score = float(injected_gate_result.score.item())
            self._best_dynamic_gate_score = min(
                self._best_dynamic_gate_score
                if self._best_dynamic_gate_score is not None
                else float("inf"),
                injected_gate_score,
            )
        self._intervened = self._interventions >= self.max_interventions
        self.records.append(record)
        return callback_kwargs
