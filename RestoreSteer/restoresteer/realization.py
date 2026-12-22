"""Realize RGB proposals in latent space and test the response at the same noise level."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .endpoints import endpoint_from_reestimated_velocity
from .flow_prior import tensor_rms
from .ownership import ownership_corrected_live_latents
from .records import StructureTransportRecord
from .response import (
    bounded_realization_error_cancellation,
    trajectory_only_response_certificate,
    trajectory_only_response_is_safe,
)
from .scores import CompatibilityResult


class Realization:
    @torch.no_grad()
    def _select_global_projection_amplitude(
        self, source: torch.Tensor, full_projection: torch.Tensor, record: StructureTransportRecord
    ) -> tuple[torch.Tensor, CompatibilityResult]:
        result = self.energy.evaluate(full_projection)
        record.global_projection_scale = 1.0
        record.global_projection_selected = True
        return (full_projection, result)

    def _smooth_project(self, delta: torch.Tensor, maximum_rms: float) -> None:
        with torch.no_grad():
            unpacked = self._adapter.unpack(delta).float()
            if unpacked.ndim == 5:
                batch, channels, frames, height, width = unpacked.shape
            elif unpacked.ndim == 4:
                batch, channels, height, width = unpacked.shape
                frames = 1
            else:
                raise ValueError("unpacked flow latents must be 4-D (FLUX.2) or 5-D (Qwen)")
            spatial = unpacked.reshape(batch * channels * frames, 1, height, width)
            low_size = (
                max(1, (height + self.residual_spatial_factor - 1) // self.residual_spatial_factor),
                max(1, (width + self.residual_spatial_factor - 1) // self.residual_spatial_factor),
            )
            spatial = F.interpolate(spatial, size=low_size, mode="area")
            spatial = F.interpolate(
                spatial, size=(height, width), mode="bilinear", align_corners=False
            )
            projected_spatial = spatial.reshape(batch, channels, frames, height, width)
            if unpacked.ndim == 4:
                projected_spatial = projected_spatial.squeeze(2)
            projected = self._adapter.pack(projected_spatial)
            delta.copy_(projected.to(delta))
            rms = tensor_rms(delta)
            if float(rms.item()) > maximum_rms:
                delta.mul_(maximum_rms / (rms + 1e-12))

    def _clip_total_delta(self, delta: torch.Tensor) -> torch.Tensor:
        rms = tensor_rms(delta)
        if float(rms.item()) <= self.max_endpoint_delta_rms:
            return delta
        return delta * (self.max_endpoint_delta_rms / (rms + 1e-12))

    @torch.no_grad()
    def _same_time_reestimated_endpoint(
        self, live_latents: torch.Tensor, state, record: StructureTransportRecord, *, label: str
    ) -> tuple[torch.Tensor, torch.Tensor, CompatibilityResult]:
        live_latents = live_latents.to(state.model_output)
        sigma = float(state.next_sigma)
        if sigma > 0.0:
            velocity, count = self.flow_observer.velocity_at_timestep(
                live_latents, state, float(state.next_timestep)
            )
            record.prior_probe_forwards += int(count)
            clean_endpoint = endpoint_from_reestimated_velocity(live_latents, velocity, sigma=sigma)
        else:
            clean_endpoint = live_latents
        image = self._adapter.decode(clean_endpoint).float()
        record.vae_decodes += 1
        result = self.energy.evaluate(image)
        return (clean_endpoint, image, result)

    @torch.no_grad()
    def _same_time_reestimated_endpoint_without_observation(
        self, live_latents: torch.Tensor, state, record: StructureTransportRecord, *, label: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Probe a live state without evaluating the degraded observation.

        This is deliberately separate from ``_same_time_reestimated_endpoint``:
        the deferred noise corrector is certified only in trajectory endpoint
        space, so even an unused call to ``self.energy`` would violate its
        measurement contract.
        """
        live_latents = live_latents.to(state.model_output)
        sigma = float(state.next_sigma)
        if sigma > 0.0:
            velocity, count = self.flow_observer.velocity_at_timestep(
                live_latents, state, float(state.next_timestep)
            )
            record.prior_probe_forwards += int(count)
            clean_endpoint = endpoint_from_reestimated_velocity(live_latents, velocity, sigma=sigma)
        else:
            clean_endpoint = live_latents
        image = self._adapter.decode(clean_endpoint).float()
        record.vae_decodes += 1
        return (clean_endpoint, image)

    @torch.no_grad()
    def _complete_trajectory_introduced_noise_corrector(
        self,
        latents: torch.Tensor,
        state,
        record: StructureTransportRecord,
        callback_kwargs,
        *,
        step: int,
        phase: str,
    ):
        """Finish a committed structure transaction without any LR query."""
        predictor_error = self._predictor_realization_error
        owner_step = self._same_noise_predictor_owner_step
        if predictor_error is None or owner_step is None:
            raise RuntimeError(
                "trajectory noise corrector requires the last structure owner and its measured realization error"
            )
        baseline_live = latents.detach()
        baseline_endpoint, baseline_image = (
            self._same_time_reestimated_endpoint_without_observation(
                baseline_live, state, record, label="trajectory_noise_corrector_baseline"
            )
        )
        endpoint_corrector = bounded_realization_error_cancellation(
            predictor_error.to(baseline_endpoint),
            maximum_rms=self.same_noise_observation_ownership_max_endpoint_rms,
        )
        corrector_rms = float(tensor_rms(endpoint_corrector).item())
        # Keep the reference VAE call sequence without exporting intermediate images.
        self._adapter.decode(baseline_endpoint.float() + endpoint_corrector).float()
        record.vae_decodes += 1
        certified_trials = []
        if corrector_rms > 1e-12:
            for strength_value in self.same_noise_observation_ownership_strengths:
                strength = float(strength_value)
                if strength <= 0.0:
                    continue
                trial_live = ownership_corrected_live_latents(
                    baseline_live,
                    endpoint_corrector,
                    sigma=float(state.next_sigma),
                    strength=strength,
                )
                trial_endpoint, trial_image = (
                    self._same_time_reestimated_endpoint_without_observation(
                        trial_live,
                        state,
                        record,
                        label=f"trajectory_noise_corrector_step_{step + 1:03d}_strength_{strength:.2f}".replace(
                            ".", "p"
                        ),
                    )
                )
                certificate = trajectory_only_response_certificate(
                    baseline_endpoint, endpoint_corrector, trial_endpoint
                )
                accepted = trajectory_only_response_is_safe(
                    certificate,
                    minimum_target_reduction=self.same_noise_observation_target_residual_minimum_target_reduction,
                    minimum_response_cosine=self.same_noise_observation_target_residual_minimum_response_cosine,
                    maximum_orthogonal_ratio=self.same_noise_observation_target_residual_maximum_orthogonal_ratio,
                )
                trial = {
                    "stage": "same_noise_trajectory_introduced_noise_corrector",
                    "one_based_step": int(step + 1),
                    "strength": strength,
                    "observation_score": None,
                    "target_endpoint_rms": float(certificate["realized_target_rms"]),
                    "corrector_rms": corrector_rms,
                    "uses_observation_score": False,
                    **certificate,
                    "accepted": bool(accepted),
                    "identity_reference": False,
                    "live": trial_live,
                    "image": trial_image,
                }
                record.same_noise_predictor_corrector_trial_count += 1
                record.same_noise_trajectory_noise_corrector_trial_count += 1
                if accepted:
                    certified_trials.append(trial)
        selected = None
        if certified_trials:
            maximum_gain = max((float(item["target_reduction"]) for item in certified_trials))
            retained = [
                item
                for item in certified_trials
                if float(item["target_reduction"]) + 1e-12
                >= self.same_noise_intent_completion_gain_retention * maximum_gain
            ]
            selected = min(
                retained,
                key=lambda item: (float(item["strength"]), float(item["realized_target_rms"])),
            )
        if selected is None:
            time_delta = torch.zeros_like(latents)
        else:
            time_delta = selected["live"].to(latents) - baseline_live.to(latents)
        record.transport_coefficient = 0.0
        record.time_aligned_delta_l2 = float(tensor_rms(time_delta).item())
        record.latent_delta_l2 = record.time_aligned_delta_l2
        callback_kwargs["latents"] = latents + time_delta
        record.injected = bool(record.latent_delta_l2 > 0.0)
        record.action_kind = "trajectory_only_introduced_noise_corrector"
        record.rejection_reason = None if record.injected else "identity_fallback"
        self._predictor_full_intent = None
        self._predictor_applied_intent = None
        self._predictor_realization_error = None
        self._predictor_gain = None
        self._same_noise_predictor_owner_step = None
        self._same_noise_adaptive_middle_completed = True
        self._realization_debt_active = False
        self._realization_debt_target_score = None
        if record.injected:
            self._interventions += 1
            self._last_intervention_step = int(step)
            self._phase_interventions[phase] += 1
        self._intervened = self._interventions >= self.max_interventions
        self.records.append(record)
        return callback_kwargs

    def _realize_latent_update(
        self,
        endpoint: torch.Tensor,
        current: torch.Tensor,
        warped: torch.Tensor,
        record: StructureTransportRecord,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, float | None]:
        with torch.no_grad():
            warp_delta = self._adapter.cycle_compensated_delta(
                current, warped, output_dtype=endpoint.dtype
            ).float()
            record.vae_encodes += 2
            candidates = []
            realization_scales = self.latent_scales
            for scale in realization_scales:
                candidate_delta = self._clip_total_delta(warp_delta * scale)
                if scale == 0.0:
                    decoded = current.detach().clone().float()
                else:
                    decoded = self._adapter.decode(endpoint.float() + candidate_delta).float()
                    record.vae_decodes += 1
                result = self.energy.evaluate(decoded)
                score = float(result.score.item())
                candidates.append(
                    {"score": score, "delta": candidate_delta, "image": decoded, "scale": scale}
                )
            selected = min(candidates, key=lambda item: float(item["score"]))
            best_score = float(selected["score"])
            best_delta = selected["delta"]
            best_image = selected["image"]
            best_scale = float(selected["scale"])
        with torch.inference_mode(False), torch.enable_grad():
            endpoint_ref = endpoint.detach().clone().float()
            fixed_delta = best_delta.detach().clone().float()
            appearance_anchor = best_image.detach().clone().float()
            residual = torch.nn.Parameter(torch.zeros_like(endpoint_ref, dtype=torch.float32))
            optimizer = torch.optim.Adam([residual], lr=self.residual_lr)
            for iteration in range(1, self.residual_steps + 1):
                optimizer.zero_grad(set_to_none=True)
                decoded = self._adapter.decode_with_grad(
                    endpoint_ref + fixed_delta + residual
                ).float()
                compatibility = self.energy(decoded)
                regularization = residual.square().mean()
                appearance = (decoded - appearance_anchor).abs().mean()
                loss = (
                    compatibility.score
                    + self.residual_regularization * regularization
                    + self.residual_appearance * appearance
                )
                loss.backward()
                optimizer.step()
                self._smooth_project(residual, self.residual_max_rms)
                with torch.no_grad():
                    candidate_delta = self._clip_total_delta(fixed_delta + residual)
                    realized = self._adapter.decode(endpoint_ref + candidate_delta).float()
                    record.vae_decodes += 2
                    result = self.energy.evaluate(realized)
                    score = float(result.score.item())
                    candidates.append(
                        {
                            "score": score,
                            "delta": candidate_delta.detach().clone(),
                            "image": realized.detach().clone(),
                            "scale": best_scale,
                        }
                    )
            selected = min(candidates, key=lambda item: float(item["score"]))
            best_score = float(selected["score"])
            best_delta = selected["delta"]
            best_image = selected["image"]
            best_scale = float(selected["scale"])
        return (best_delta, best_image, best_score)
