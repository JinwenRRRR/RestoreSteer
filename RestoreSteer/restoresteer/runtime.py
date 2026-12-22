from __future__ import annotations

import json
from pathlib import Path
from types import MethodType

import torch
from PIL import Image


def pil_to_neg1_tensor(
    image: Image.Image, width: int, height: int, device: torch.device | str | None = None
) -> torch.Tensor:
    import numpy as np

    resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    array = np.asarray(resized).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
    tensor = tensor.unsqueeze(0)
    return tensor.to(device) if device is not None else tensor


def load_flow_pipeline(backend: str, model_path: str, device: str, dtype: str, offload: str):
    """Paper backbones in BF16, with the original per-backbone placement."""
    if dtype != "bfloat16" or offload != {"qwen": "none", "flux2": "model"}[backend]:
        raise ValueError("Incompatible precision or placement for the paper protocol")
    path = Path(model_path).expanduser()
    if backend == "qwen":
        from diffusers import QwenImageEditPlusPipeline

        pipe = QwenImageEditPlusPipeline.from_pretrained(
            str(path), torch_dtype=torch.bfloat16, local_files_only=True
        )
        pipe.to(device)
        pipe.set_progress_bar_config(disable=False)
        return pipe

    from accelerate.hooks import remove_hook_from_module
    from diffusers import Flux2KleinPipeline

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if json.loads((path / "model_index.json").read_text())["_class_name"] != "Flux2KleinPipeline":
        raise ValueError("Expected a local FLUX.2-klein-base-9B Diffusers snapshot")
    pipe = Flux2KleinPipeline.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=device)
    # ObsRefine differentiates through the VAE. Keep it resident across calls.
    remove_hook_from_module(pipe.vae, recurse=True)
    excluded = list(getattr(pipe, "_exclude_from_cpu_offload", ()))
    if "vae" not in excluded:
        excluded.append("vae")
    pipe._exclude_from_cpu_offload = excluded
    with torch.inference_mode(False):
        pipe.vae.to(device).eval().requires_grad_(False)
    pipe._all_hooks = [
        hook
        for hook in getattr(pipe, "_all_hooks", ())
        if getattr(hook, "model", None) is not pipe.vae
    ]

    def _maybe_free_model_hooks_without_reinstall(self):
        for component in self.components.values():
            reset_cache = getattr(component, "_reset_stateful_cache", None)
            if callable(reset_cache):
                reset_cache()
        with torch.inference_mode(False):
            for hook in self._all_hooks:
                hook.offload()
            self.vae.to(device).eval().requires_grad_(False)

    pipe.maybe_free_model_hooks = MethodType(_maybe_free_model_hooks_without_reinstall, pipe)
    pipe.set_progress_bar_config(disable=False)
    return pipe
