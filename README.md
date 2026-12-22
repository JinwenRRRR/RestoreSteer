<div align="center">

# RestoreSteer

[**RestoreSteer**](#restoresteer-adaptive-flow-control-for-faithful-image-restoration) · [**RestoreSteerV2**](#restoresteerv2) · [**Setup**](#setup) · [**Quick Demo**](#quick-demo) · [**Dataset**](#dataset) · [**Citation**](#citation)

</div>

## 🔥 Latest News

- **[Dec 2026]** We created the RestoreSteer code repository.
- **[Dec 2026]** We’re excited to share that **RestoreSteer** has been accepted at **ICLR 2027**!

## RestoreSteer: Adaptive Flow Control for Faithful Image Restoration

**ICLR 2027** · [arXiv](https://arxiv.org/pdf/2612.30822) · [Code](RestoreSteer/) · [Paper Results](RestoreSteer/REPRODUCTION.md#paper-results) · [Reproduction Guide](RestoreSteer/REPRODUCTION.md)
<!-- arXiv URL: -->

This is the official implementation of **RestoreSteer**, a training-free method for image restoration with frozen flow-based image editors. It supports **4× super-resolution, deblurring, denoising, dehazing, low-light enhancement, and colorization** with Qwen-Image-Edit and FLUX.2.

RestoreSteer uses the degraded image to guide the editor throughout sampling. **RouteCal** steers the initial scene layout and appearance. **StructAlign** corrects spatial drift as object boundaries emerge. **ObsRefine** refines the details by checking how closely the predicted image matches the input after applying the degradation model.

## RestoreSteerV2

❗❗❗**We acknowledge that RestoreSteer is a relatively complex controller. We’ve developed a simpler control version, which will be released soon — stay tuned!**

## Setup

### 1. Create the environment

Run all commands from the repository root. The two projects share one [environment](requirements.txt). You’ll need Git and a CUDA GPU with BF16 support.

```bash
conda create -n restoresteer python=3.10 -y
conda activate restoresteer
python -m pip install -r requirements.txt
```

### 2. Download a backbone

Choose [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) or [FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B). Download the full Diffusers snapshot and set the corresponding environment variable. RestoreSteer requires no additional checkpoint.

```bash
# Qwen-Image-Edit
export QWEN_MODEL=/path/to/Qwen-Image-Edit-2511

# FLUX.2
export FLUX2_MODEL=/path/to/FLUX.2-klein-base-9B
```

## Quick Demo


```bash
bash RestoreSteer/run.sh --backend qwen --gpus 0 --tasks HAZE --input RestoreSteer/crop1m_haze_000.png  --qwen-model qwen-image-edit/model 
```

## Restore Your Own Images

**Single image.** To remove haze from a photograph, pass the degraded image directly to the editor.

```bash
bash RestoreSteer/run.sh \
  --backend qwen \
  --gpus 0 \
  --tasks HAZE \
  --input photos/hazy.png \
  --output outputs
```

**Folder of images.** To deblur a folder with FLUX.2, distribute the images across GPUs 0 and 2. Each GPU loads one model replica. Repeat the command with `--resume` to continue an interrupted run.

```bash
bash RestoreSteer/run.sh \
  --backend flux2 \
  --gpus 0,2 \
  --tasks BLUR \
  --input photos/blurred/ \
  --output outputs \
  --resume
```

Each result is saved as `<output>/<backend>/full/<task>/<image_name>/final.png`. Use distinct filename stems within a folder.

### Supported Tasks

| Task | `--tasks` | Input width and height |
| --- | --- | --- |
| Super-resolution (4×) | `SUPER_RESOLUTION` | Multiples of 4 |
| Deblurring | `BLUR` | Multiples of 16 |
| Denoising | `NOISE` | Multiples of 16 |
| Dehazing | `HAZE` | Multiples of 16 |
| Low-light enhancement | `LOW_LIGHT` | Multiples of 16 |
| Colorization | `COLORIZATION` | Multiples of 16 |

### Key Options

| Option | Usage |
| --- | --- |
| `--backend` | Select `qwen`, `flux2`, or `all` to run both sequentially. |
| `--input` | Supply one image or a folder. Choose one task per input. |
| `--gpus` | Select GPU IDs, e.g. `0` or `0,2,3`. |
| `--limit` | Process the first N images per task. |
| `--resume` | Reuse completed outputs with matching run settings and file hashes. |
| `--dry-run` | Preview the run without loading model weights. |

RestoreSteer automatically selects the [sampling schedule](RestoreSteer/restoresteer/controller.py) and [task prompt](RestoreSteer/restoresteer/prompts.json).

## Dataset

**RestoreSteer_Benchmark_300** contains the 300 image pairs used in the paper. Each of the six tasks includes 50 degraded inputs (`LQ`) and 50 corresponding ground-truth images (`GT`).

**[Download RestoreSteer_Benchmark_300 from Baidu Netdisk](https://pan.baidu.com/s/1yCD2X33LadA0snS4RdmwKA?pwd=1234)** · Extraction code `1234` · ZIP, ~340 MB

Extract the archive and point `RESTORESTEER_DATA` to the directory containing the six task folders. To try the first five dehazing examples, run the following commands from the repository root.

```bash
export RESTORESTEER_DATA=/path/to/RestoreSteer_Benchmark_300
bash RestoreSteer/run.sh --backend qwen --gpus 0 --tasks HAZE --limit 5 --resume
```

See the [reproduction guide](RestoreSteer/REPRODUCTION.md#reproduce-the-benchmark) for the full benchmark, evaluation commands, and component ablations.

## Acknowledgements

We thank the teams behind [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), and [Diffusers](https://github.com/huggingface/diffusers) for making their models and tools available.

## Citation

If you find RestoreSteer useful in your research, please cite our paper.

```bibtex
@misc{liang2026restoresteeradaptiveflowcontrol,
      title={RestoreSteer: Adaptive Flow Control for Faithful Image Restoration}, 
      author={Jinwen Liang and Jie Liu and Jie Tang},
      year={2026},
      eprint={2612.30822},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.30822}, 
}
```

