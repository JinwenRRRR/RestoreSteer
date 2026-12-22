from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def tensor_rms(value: torch.Tensor) -> torch.Tensor:
    return value.float().square().mean().sqrt()


@dataclass
class FlowStepState:
    step_index: int
    timestep: float
    next_timestep: float
    current_sigma: float
    next_sigma: float
    sample_before: torch.Tensor
    sample_after: torch.Tensor
    model_output: torch.Tensor
    transformer_contexts: list[dict[str, Any]]

    @property
    def native_delta(self) -> torch.Tensor:
        return self.sample_after - self.sample_before


class QwenFlowObserver:
    """Capture scheduler state and optionally evaluate same-time velocities."""

    def __init__(self, pipeline, true_cfg_scale: float, enable_velocity_probe: bool) -> None:
        if bool(pipeline.scheduler.config.get("stochastic_sampling", False)):
            raise ValueError(
                "prior-compatible endpoint transport currently requires deterministic Flow Euler sampling"
            )
        self.pipeline = pipeline
        self.true_cfg_scale = float(true_cfg_scale)
        self.enable_velocity_probe = bool(enable_velocity_probe)
        self.last_state: FlowStepState | None = None
        self._recent_contexts: list[dict[str, Any]] = []
        self._probing = False
        self._original_scheduler_step = pipeline.scheduler.step
        self._original_transformer_forward = pipeline.transformer.forward
        self._install()

    def _install(self) -> None:
        observer = self

        def observed_forward(*args, **kwargs):
            result = observer._original_transformer_forward(*args, **kwargs)
            if observer.enable_velocity_probe and (not observer._probing):
                if args:
                    raise RuntimeError(
                        "Qwen velocity recorder expects transformer calls with keyword arguments"
                    )
                observer._recent_contexts.append(dict(kwargs))
                observer._recent_contexts = observer._recent_contexts[-2:]
            return result

        def observed_scheduler_step(model_output, timestep, sample, *args, **kwargs):
            result = observer._original_scheduler_step(
                model_output, timestep, sample, *args, **kwargs
            )
            used_index = int(observer.pipeline.scheduler.step_index) - 1
            sigmas = observer.pipeline.scheduler.sigmas
            timesteps = observer.pipeline.scheduler.timesteps
            output_sample = result[0] if isinstance(result, tuple) else result.prev_sample
            current_timestep = float(timesteps[used_index].detach().float().cpu())
            if used_index + 1 < len(timesteps):
                next_timestep = float(timesteps[used_index + 1].detach().float().cpu())
            else:
                next_timestep = 0.0
            observer.last_state = FlowStepState(
                step_index=used_index,
                timestep=current_timestep,
                next_timestep=next_timestep,
                current_sigma=float(sigmas[used_index].detach().float().cpu()),
                next_sigma=float(sigmas[used_index + 1].detach().float().cpu()),
                sample_before=sample,
                sample_after=output_sample,
                model_output=model_output,
                transformer_contexts=list(observer._recent_contexts),
            )
            observer._recent_contexts.clear()
            return result

        self.pipeline.transformer.forward = observed_forward
        self.pipeline.scheduler.step = observed_scheduler_step

    def reset(self) -> None:
        self.last_state = None
        self._recent_contexts.clear()

    def state_for_callback(self, solver_index: int) -> FlowStepState:
        state = self.last_state
        if state is None:
            raise RuntimeError("Qwen scheduler state was not captured before callback")
        if state.step_index != int(solver_index):
            raise RuntimeError(
                f"captured scheduler step {state.step_index}, callback requested {solver_index}"
            )
        return state

    @torch.no_grad()
    def velocity_at_timestep(
        self, latents: torch.Tensor, state: FlowStepState, timestep: float
    ) -> tuple[torch.Tensor, int]:
        """Evaluate the frozen Qwen velocity at an arbitrary saved Flow time.

        ``state`` supplies only the invariant text/image conditioning context.
        The editable latent and timestep are replaced explicitly.  This is the
        primitive used by checkpoint resampling: an early latent is advanced
        through the *original* sigma schedule instead of being inserted at an
        incompatible late timestep.
        """
        if not self.enable_velocity_probe:
            raise RuntimeError("velocity probe was not enabled")
        contexts = state.transformer_contexts
        if not contexts:
            raise RuntimeError("no Qwen transformer conditioning context was captured")
        contexts = contexts[-2:] if len(contexts) >= 2 else contexts
        predictions = []
        self._probing = True
        try:
            for index, captured in enumerate(contexts):
                kwargs = dict(captured)
                hidden_states = kwargs["hidden_states"]
                if hidden_states.shape[0] != latents.shape[0]:
                    raise ValueError("velocity probe batch differs from captured Qwen batch")
                if hidden_states.shape[1] < latents.shape[1]:
                    raise ValueError("captured hidden states are shorter than editable latents")
                kwargs["hidden_states"] = torch.cat(
                    [latents, hidden_states[:, latents.shape[1] :]], dim=1
                )
                old_timestep = kwargs["timestep"]
                kwargs["timestep"] = torch.full_like(old_timestep, float(timestep) / 1000.0)
                label = "cond" if index == 0 else "uncond"
                with self.pipeline.transformer.cache_context(label):
                    prediction = self._original_transformer_forward(**kwargs)[0]
                predictions.append(prediction[:, : latents.shape[1]])
        finally:
            self._probing = False
        if len(predictions) == 1:
            return (predictions[0], 1)
        cond, uncond = (predictions[0], predictions[1])
        combined = uncond + self.true_cfg_scale * (cond - uncond)
        cond_norm = torch.norm(cond, dim=-1, keepdim=True)
        combined_norm = torch.norm(combined, dim=-1, keepdim=True).clamp_min(1e-12)
        return (combined * (cond_norm / combined_norm), 2)

    @torch.no_grad()
    def velocity_at(self, latents: torch.Tensor, state: FlowStepState) -> tuple[torch.Tensor, int]:
        """Evaluate the velocity at the post-step time retained by ``state``."""
        return self.velocity_at_timestep(latents, state, state.next_timestep)


class Flux2FlowObserver:
    """Capture and probe the official diffusers FLUX.2 Euler trajectory.

    FLUX.2-dev uses embedded guidance in one transformer call, while the
    undistilled FLUX.2 Klein base pipeline uses cond/uncond true CFG calls.
    The generated latent tokens precede immutable reference-image tokens in
    ``hidden_states``; same-time probing replaces only that generated prefix.
    """

    def __init__(self, pipeline, enable_velocity_probe: bool) -> None:
        if bool(pipeline.scheduler.config.get("stochastic_sampling", False)):
            raise ValueError("FLUX.2 steering requires deterministic Flow Euler sampling")
        self.pipeline = pipeline
        self.enable_velocity_probe = bool(enable_velocity_probe)
        self.last_state: FlowStepState | None = None
        self._recent_contexts: list[dict[str, Any]] = []
        self._probing = False
        self._original_scheduler_step = pipeline.scheduler.step
        self._original_transformer_forward = pipeline.transformer.forward
        self._install()

    def _install(self) -> None:
        observer = self

        def observed_forward(*args, **kwargs):
            result = observer._original_transformer_forward(*args, **kwargs)
            if observer.enable_velocity_probe and (not observer._probing):
                if args:
                    raise RuntimeError(
                        "FLUX.2 velocity recorder expects keyword transformer arguments"
                    )
                observer._recent_contexts.append(dict(kwargs))
            return result

        def observed_scheduler_step(model_output, timestep, sample, *args, **kwargs):
            result = observer._original_scheduler_step(
                model_output, timestep, sample, *args, **kwargs
            )
            used_index = int(observer.pipeline.scheduler.step_index) - 1
            sigmas = observer.pipeline.scheduler.sigmas
            timesteps = observer.pipeline.scheduler.timesteps
            output_sample = result[0] if isinstance(result, tuple) else result.prev_sample
            next_timestep = (
                float(timesteps[used_index + 1].detach().float().cpu())
                if used_index + 1 < len(timesteps)
                else 0.0
            )
            contexts = [dict(item) for item in observer._recent_contexts]
            observer.last_state = FlowStepState(
                step_index=used_index,
                timestep=float(timesteps[used_index].detach().float().cpu()),
                next_timestep=next_timestep,
                current_sigma=float(sigmas[used_index].detach().float().cpu()),
                next_sigma=float(sigmas[used_index + 1].detach().float().cpu()),
                sample_before=sample,
                sample_after=output_sample,
                model_output=model_output,
                transformer_contexts=contexts,
            )
            observer._recent_contexts = []
            return result

        self.pipeline.transformer.forward = observed_forward
        self.pipeline.scheduler.step = observed_scheduler_step

    def reset(self) -> None:
        self.last_state = None
        self._recent_contexts = []

    def state_for_callback(self, solver_index: int) -> FlowStepState:
        state = self.last_state
        if state is None:
            raise RuntimeError("FLUX.2 scheduler state was not captured before callback")
        if state.step_index != int(solver_index):
            raise RuntimeError(
                f"captured FLUX.2 step {state.step_index}, callback requested {solver_index}"
            )
        return state

    @torch.no_grad()
    def velocity_at_timestep(
        self, latents: torch.Tensor, state: FlowStepState, timestep: float
    ) -> tuple[torch.Tensor, int]:
        if not self.enable_velocity_probe:
            raise RuntimeError("FLUX.2 velocity probe was not enabled")
        if not state.transformer_contexts:
            raise RuntimeError("no FLUX.2 transformer context was captured")
        predictions = []
        self._probing = True
        try:
            for index, captured in enumerate(state.transformer_contexts):
                kwargs = dict(captured)
                hidden_states = kwargs["hidden_states"]
                if hidden_states.shape[0] != latents.shape[0]:
                    raise ValueError("velocity probe batch differs from captured FLUX.2 batch")
                if hidden_states.shape[1] < latents.shape[1]:
                    raise ValueError(
                        "captured FLUX.2 hidden states are shorter than editable tokens"
                    )
                kwargs["hidden_states"] = torch.cat(
                    [latents, hidden_states[:, latents.shape[1] :]], dim=1
                )
                kwargs["timestep"] = torch.full_like(kwargs["timestep"], float(timestep) / 1000.0)
                label = "cond" if index == 0 else "uncond"
                cache_context = getattr(self.pipeline.transformer, "cache_context", None)
                if cache_context is None:
                    prediction = self._original_transformer_forward(**kwargs)[0]
                else:
                    with cache_context(label):
                        prediction = self._original_transformer_forward(**kwargs)[0]
                predictions.append(prediction[:, : latents.shape[1]])
        finally:
            self._probing = False
        if len(predictions) == 1:
            return (predictions[0], 1)
        if len(predictions) != 2:
            raise RuntimeError(
                f"expected one embedded-guidance call or two CFG calls, got {len(predictions)}"
            )
        cond, uncond = predictions
        scale = float(getattr(self.pipeline, "guidance_scale", 1.0))
        return (uncond + scale * (cond - uncond), 2)

    @torch.no_grad()
    def velocity_at(self, latents: torch.Tensor, state: FlowStepState) -> tuple[torch.Tensor, int]:
        return self.velocity_at_timestep(latents, state, state.next_timestep)


def install_qwen_flow_observer(
    pipeline, true_cfg_scale: float, enable_velocity_probe: bool = False
) -> QwenFlowObserver:
    existing = getattr(pipeline, "_restoresteer_flow_observer", None)
    if existing is not None:
        if enable_velocity_probe and (not existing.enable_velocity_probe):
            raise RuntimeError("existing Qwen Flow observer was installed without velocity probing")
        return existing
    observer = QwenFlowObserver(pipeline, true_cfg_scale, enable_velocity_probe)
    pipeline._restoresteer_flow_observer = observer
    return observer


def install_flux2_flow_observer(pipeline, enable_velocity_probe: bool = False) -> Flux2FlowObserver:
    existing = getattr(pipeline, "_restoresteer_flow_observer", None)
    if existing is not None:
        if not isinstance(existing, Flux2FlowObserver):
            raise RuntimeError("pipeline already has a non-FLUX.2 flow observer")
        if enable_velocity_probe and (not existing.enable_velocity_probe):
            raise RuntimeError("existing FLUX.2 observer lacks velocity probing")
        return existing
    observer = Flux2FlowObserver(pipeline, enable_velocity_probe)
    pipeline._restoresteer_flow_observer = observer
    return observer


def install_flow_observer(
    pipeline, backend: str, true_cfg_scale: float = 1.0, enable_velocity_probe: bool = False
):
    normalized = str(backend).lower().replace(".", "")
    if normalized == "qwen":
        return install_qwen_flow_observer(
            pipeline, true_cfg_scale=true_cfg_scale, enable_velocity_probe=enable_velocity_probe
        )
    if normalized == "flux2":
        return install_flux2_flow_observer(pipeline, enable_velocity_probe=enable_velocity_probe)
    raise ValueError(f"unsupported flow backend {backend!r}")
