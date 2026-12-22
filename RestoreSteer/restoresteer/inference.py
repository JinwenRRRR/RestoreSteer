"""The paper inference path. GT is never passed to the controller."""

import json
from pathlib import Path

import torch

from .controller import build_controller, schedule_for
from .flow_prior import install_flow_observer
from .flux2_adapter import adapter_factory_for_backend
from .runtime import load_flow_pipeline, pil_to_neg1_tensor

PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text())
SEED = 12345


class Restorer:
    def __init__(self, backend, model):
        self.backend = backend
        self.pipe = load_flow_pipeline(
            backend,
            str(model),
            device="cuda:0",
            dtype="bfloat16",
            offload="model" if backend == "flux2" else "none",
        )
        self.adapter = adapter_factory_for_backend(backend)
        self.observer = install_flow_observer(
            self.pipe, backend=backend, true_cfg_scale=4.0, enable_velocity_probe=True
        )
        for name in ("transformer", "text_encoder", "vae"):
            component = getattr(self.pipe, name, None)
            if component is not None:
                component.eval().requires_grad_(False)

    def __call__(self, image, task, size, variant="full"):
        image = image.convert("RGB")
        width, height = size
        scale = 4 if task == "SUPER_RESOLUTION" else 1
        if size != (scale * image.width, scale * image.height) or width % 16 or height % 16:
            raise ValueError(
                f"{task} needs a {scale}x output canvas aligned to 16 pixels, got {image.size} -> {size}"
            )
        schedule = schedule_for(self.backend, variant)
        observation = pil_to_neg1_tensor(image, image.width, image.height)
        callback = build_controller(schedule, task, observation, size, self.observer, self.adapter)
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        self.observer.reset()
        options = (
            dict(negative_prompt=" ", true_cfg_scale=4.0)
            if self.backend == "qwen"
            else dict(guidance_scale=4.0)
        )
        # Keep controller construction outside inference mode. ObsRefine needs
        # ordinary tensors for the locally differentiable VAE subproblem.
        with torch.inference_mode():
            image = self.pipe(
                image=[image],
                prompt=PROMPTS[task],
                num_inference_steps=schedule.steps,
                width=width,
                height=height,
                generator=generator,
                callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=["latents"],
                **options,
            ).images[0]
        return image.convert("RGB"), callback.records
