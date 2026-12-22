"""Step decisions and diagnostics for RouteCal and StructAlign."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class StructureTransportRecord:
    step: int
    tau: float
    candidate: bool
    control_phase: str = "structure_transport"
    injected: bool = False
    rejection_reason: str | None = None
    action_kind: str = "none"
    observation_score: float | None = None
    proposal_observation_score: float | None = None
    injected_observation_score: float | None = None
    local_observation_score: float | None = None
    local_warp_improved: bool | None = None
    warp_selected_identity: bool | None = None
    global_projection_applied: bool = False
    global_projection_selected: bool = False
    global_projection_line_search_applied: bool = False
    global_projection_scale: float = 1.0
    joint_target_score: float | None = None
    warp_max_displacement_pixels: float = 0.0
    warp_parameterization: str = "dense"
    warp_acceptance_margin: float = 0.0
    warp_svf_velocity_rms_pixels: float = 0.0
    warp_selected_component: str | None = None
    endpoint_delta_l2: float | None = None
    time_aligned_delta_l2: float | None = None
    latent_delta_l2: float | None = None
    native_step_l2: float | None = None
    sigma_current: float | None = None
    sigma_next: float | None = None
    data_coefficient: float | None = None
    transport_coefficient: float | None = None
    same_noise_native_reestimated_score: float | None = None
    same_noise_observation_target_residual_trial_count: int = 0
    same_noise_predictor_corrector_trial_count: int = 0
    same_noise_trajectory_noise_corrector_trial_count: int = 0
    same_noise_dynamic_second_structure_required: bool | None = None
    same_noise_dynamic_second_structure_gate_reason: str | None = None
    vae_decodes: int = 0
    vae_encodes: int = 0
    prior_probe_forwards: int = 0
    intervention_phase: str | None = None
    intervention_index: int | None = None
    three_stage_hybrid_policy: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)
