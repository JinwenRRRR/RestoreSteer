"""Restore images with the released paper settings."""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("NOISE", "HAZE", "LOW_LIGHT", "SUPER_RESOLUTION", "BLUR", "COLORIZATION")
VARIANTS = ("full", "no-routecal", "no-structalign", "no-obsrefine")


def gpu_list(value):
    devices = value.split(",")
    if not all(device.isdigit() for device in devices) or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("Use distinct GPU IDs, e.g. 0,2,3")
    return devices


def add_options(parser):
    parser.add_argument("--gpus", type=gpu_list, default=os.environ.get("GPU_IDS", "0"))
    parser.add_argument("--backend", choices=("qwen", "flux2", "all"), default="qwen")
    parser.add_argument("--tasks", nargs="+", type=str.upper, choices=TASKS, default=TASKS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["full"])
    parser.add_argument("--limit", type=int, default=None, help="First N images of each task")
    parser.add_argument("--qwen-model", default=os.getenv("QWEN_MODEL"))
    parser.add_argument("--flux2-model", default=os.getenv("FLUX2_MODEL"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan without loading models"
    )


def plan(args):
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.backend == "flux2" and list(args.variants) != ["full"]:
        raise ValueError("Component ablations are Qwen-only")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.variants)) != len(args.variants):
        raise ValueError("Do not repeat tasks or variants")
    for backend in ("qwen", "flux2") if args.backend == "all" else (args.backend,):
        variants = args.variants if backend == "qwen" else ["full"]
        model = getattr(args, backend + "_model")
        if not args.dry_run and (
            not model or not (Path(model).expanduser() / "model_index.json").is_file()
        ):
            raise ValueError(f"Set --{backend}-model to a local Diffusers snapshot")
        yield backend, variants, Path(model).expanduser().resolve() if model else None


def benchmark(task, limit=None):
    lines = (ROOT / "benchmark" / f"{task}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines[:limit]]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(args):
    if args.input:
        if len(args.tasks) != 1:
            raise ValueError("Please supply exactly one --tasks value for custom input")
        from PIL import Image

        files = (
            [args.input]
            if args.input.is_file()
            else sorted(
                p
                for p in args.input.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
            )
        )
        files = files[: args.limit]
        if not files or len({p.stem for p in files}) != len(files):
            raise ValueError("Provide at least one image, with unique filename stems")
        task = args.tasks[0]
        scale = 4 if task == "SUPER_RESOLUTION" else 1
        for path in files:
            with Image.open(path) as image:
                size = [scale * x for x in image.size]
            if path.stem in ("", ".", "..") or any(x % 16 for x in size):
                raise ValueError(
                    f"Invalid name or output size {size} (multiples of 16 required): {path}"
                )
            yield task, path, dict(id=path.stem, output_size=size, lq_sha256=sha(path))
    else:
        for task in args.tasks:
            for row in benchmark(task, args.limit):
                path = args.data / task / "LQ" / (row["id"] + ".png")
                if not args.dry_run and sha(path) != row["lq_sha256"]:
                    raise ValueError(f"Input hash mismatch: {path}")
                yield task, path, row


def worker(device, backend, model, jobs):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    from PIL import Image
    from restoresteer.inference import Restorer

    restore = Restorer(backend, model)
    for task, path, row, variant, out, signature in jobs:
        print(f"[GPU {device}] {backend}/{variant}/{task}/{row['id']}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").unlink(missing_ok=True)
        with Image.open(path) as img:
            result, records = restore(img, task, tuple(row["output_size"]), variant)
        result.save(out / "final.png")
        info = {
            "signature": signature,
            "sha256": sha(out / "final.png"),
            "writes": [r.step + 1 for r in records if r.injected],
        }
        temp = out / "run.json.tmp"
        temp.write_text(json.dumps(info, indent=2) + "\n")
        temp.replace(out / "run.json")


def dispatch(fn, devices, jobs, *args):
    if not jobs:
        return
    count = min(len(devices), len(jobs))
    with ProcessPoolExecutor(
        max_workers=count,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = [
            executor.submit(fn, device, *args, jobs[i::count])
            for i, device in enumerate(devices[:count])
        ]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_options(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--data", type=Path, default=Path(os.getenv("RESTORESTEER_DATA", "data/benchmark"))
    )
    group.add_argument("--input", type=Path, help="One image or directory for a single task")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--resume", action="store_true", help="Skip matching completed outputs")
    args = parser.parse_args()
    plans = list(plan(args))
    samples = list(dataset(args))
    code = hashlib.sha256()
    code.update(Path(__file__).read_bytes())
    for p in sorted((ROOT / "restoresteer").rglob("*")):
        if p.suffix in (".py", ".json"):
            code.update(p.read_bytes())
    for backend, variants, model in plans:
        jobs = []
        for variant in variants:
            for task, path, row in samples:
                out = args.output / backend / variant / task / row["id"]
                signature = [
                    code.hexdigest(),
                    str(model),
                    backend,
                    variant,
                    task,
                    row["lq_sha256"],
                    row["output_size"],
                ]
                if args.resume and (out / "run.json").is_file() and (out / "final.png").is_file():
                    old = json.loads((out / "run.json").read_text())
                    if old["signature"] == signature and old["sha256"] == sha(out / "final.png"):
                        continue
                jobs.append((task, path, row, variant, out, signature))
        print(
            f"{backend} {variants} | {len(jobs)} pending | GPUs {args.gpus} | {args.output.resolve()}"
        )
        if not args.dry_run:
            dispatch(worker, args.gpus, jobs, backend, model)


if __name__ == "__main__":
    main()
