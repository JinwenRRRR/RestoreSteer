# Reproducing RestoreSteer · ICLR 2027

[Home](../README.md) · [Benchmark](#reproduce-the-benchmark) · [Evaluation](#evaluation) · [Method](#how-it-works) · [Code map](#code-map)

Follow the [shared installation instructions](../README.md#setup) and set both model paths to reproduce the full paper benchmark. Run the commands below from the repository root, where `requirements.txt` lives.

## Paper results

Table 1 reports the following results for the full method. Each entry gives **PSNR ↑ / SSIM ↑ / LPIPS ↓**, averaged over 50 paired images. These are the values reported in the paper. The release does not contain predictions.

| Task argument | Benchmark | Qwen-Image-Edit | FLUX.2 |
|---|---|---:|---:|
| `NOISE` | CBSD68, σ = 25 | 24.64 / .687 / .339 | 25.80 / .783 / .174 |
| `HAZE` | SOTS indoor and outdoor | 19.40 / .770 / .180 | 19.80 / .803 / .135 |
| `LOW_LIGHT` | REED N3 to N0 | 17.50 / .684 / .272 | 18.40 / .784 / .189 |
| `SUPER_RESOLUTION` | RealSR V3 ×4 | 24.89 / .679 / .286 | 21.13 / .549 / .350 |
| `BLUR` | GoPro test | 24.52 / .731 / .255 | 21.10 / .576 / .312 |
| `COLORIZATION` | FlowSteer100 | 19.36 / .631 / .397 | 24.61 / .887 / .164 |

## Reproduce the benchmark

Download [RestoreSteer_Benchmark_300](../README.md#dataset) and extract it. Set `RESTORESTEER_DATA` to the extracted `RestoreSteer_Benchmark_300` folder. It contains all 300 pairs for both backbones. The [six input indexes](benchmark/) specify sample order, source keys, crop boxes, image sizes and SHA-256 fingerprints. Keep the original PNGs unchanged so the checksums match. For other images, use [custom inference](../README.md#restore-your-own-images).

```text
$RESTORESTEER_DATA/
  HAZE/
    LQ/crop1m_haze_000.png
    GT/crop1m_haze_000.png
  SUPER_RESOLUTION/
    LQ/crop1m_super_resolution_000.png
    GT/crop1m_super_resolution_000.png
  ...
```

The first command prints the execution plan without loading any weights. The second runs a small subset. The third runs all 600 full-method cases and reuses matching results from the subset.

```bash
export RESTORESTEER_DATA=/path/to/RestoreSteer_Benchmark_300
bash RestoreSteer/run.sh --backend all --gpus 0,1,2,3 --dry-run
bash RestoreSteer/run.sh --backend qwen --gpus 0,2 --tasks HAZE BLUR --limit 2 --resume
bash RestoreSteer/run.sh --backend all --gpus 0,1,2,3 --resume
```

Predictions are saved under `outputs/<backend>/<variant>/<task>/<sample>/`. Each folder contains `final.png` and a `run.json` with the hashes, run signature and one-based write steps.

Each GPU runs an independent process with one model replica. Select physical GPU IDs using `--gpus` or `GPU_IDS`. Backbones run sequentially. Qwen stays on the GPU. FLUX.2 uses model CPU offload with its frozen VAE resident on the GPU. Multiple GPUs increase image throughput. Each replica still needs enough memory for one image.

- `--tasks` takes space-separated names from the table. The default includes all six.
- `--limit N` takes the first N images **per task**. Omit it for all 50.
- `--resume` checks the implementation, model path, input, shape and saved PNG. Use a new output root if you replace weights at the same path.
- `--variants` selects components. The three leave-one-out settings were evaluated on Qwen. With `--backend all`, FLUX.2 runs only the full method.

### Component ablations

```bash
bash RestoreSteer/run.sh --backend qwen --gpus 0,1,2,3 --resume \
  --variants full no-routecal no-structalign no-obsrefine
```

### Evaluation

The evaluation script checks the saved result and the matching reference. It computes full-canvas RGB PSNR and SSIM in [0, 1] and AlexNet LPIPS in [−1, 1], with no border shave or post-alignment. It prints task means and writes per-image CSV files under the chosen backend and variant. LPIPS requires the AlexNet checkpoint `alexnet-owt-7be5be79.pth` in the Torch Hub cache or network access on first use.

```bash
python RestoreSteer/evaluate.py --backend qwen --device cuda:0
python RestoreSteer/evaluate.py --backend flux2 --device cuda:0
python RestoreSteer/evaluate.py --backend qwen --variant no-structalign --device cuda:0
```

Match `--output`, `--tasks` and `--limit` to the inference run. Evaluation fails on missing samples. Use `--no-lpips` for a partial check only.

## How it works

| Phase | Effect on sampling | Qwen | FLUX.2 |
|---|---|---|---|
| RouteCal | Redirect early scene formation using coarse observation evidence and the cached velocity. | 5 | 10 |
| StructAlign | Fit a similarity transform and a smooth local warp, realize the proposal through the VAE and check the same-time flow response. | Adaptive window 15–24 | 19, 20, 21 |
| ObsRefine | Optimize a bounded endpoint residual against the forward observation likelihood, then check geometry and detail before accepting a write. | 25, 27, …, 39 | 35, 37, …, 49 |

The table lists one-based **opportunities** for intervention. A failed gate leaves the solver state unchanged. The fixed budgets are 40 steps for Qwen and 50 for FLUX.2, with guidance scale 4.0. The paper protocol resets a CPU generator to seed 12345 for every image, including ablations. Prompt text, native image conditioning, canvas size and scheduler behavior are part of the protocol. CUDA kernels, weights and library versions can affect numerical results and decisions near acceptance thresholds.

## Code map

| Entry | Responsibility |
|---|---|
| [run.py](run.py) · [evaluate.py](evaluate.py) | Input validation, sharding, resume and paired evaluation |
| [inference.py](restoresteer/inference.py) · [prompts.json](restoresteer/prompts.json) | Frozen pipeline invocation and the six task prompts |
| [controller.py](restoresteer/controller.py) · [tasks/](restoresteer/tasks/) | Paper schedules, component composition and task projectors |
| [flow_prior.py](restoresteer/flow_prior.py) · [Qwen](restoresteer/qwen_adapter.py) · [FLUX.2](restoresteer/flux2_adapter.py) | Scheduler observation, velocity probes and latent packing |
| [alignment.py](restoresteer/alignment.py) · [geometry.py](restoresteer/geometry.py) · [realization.py](restoresteer/realization.py) | Early and middle control, geometric proposals and latent writes |
| [obsrefine.py](restoresteer/obsrefine.py) · [observation.py](restoresteer/observation.py) · [proximal.py](restoresteer/proximal.py) | Late control, forward likelihood and latent optimization |
