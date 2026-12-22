"""Evaluate exactly the requested benchmark rows, without decoding the model."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import run
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def paired_metrics(
    prediction: Image.Image, target: Image.Image, lpips_model=None, device=None
) -> dict[str, float | None]:
    if prediction.size != target.size:
        raise ValueError(f"prediction/GT mismatch: {prediction.size} != {target.size}")
    pred = np.asarray(prediction.convert("RGB"), dtype=np.float32) / 255.0
    gt = np.asarray(target.convert("RGB"), dtype=np.float32) / 255.0
    lpips_value = None
    if lpips_model is not None:
        pred_tensor = torch.from_numpy(pred.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
        gt_tensor = torch.from_numpy(gt.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            lpips_value = float(lpips_model(pred_tensor * 2 - 1, gt_tensor * 2 - 1).mean().item())
    return {
        "psnr_gt": float(peak_signal_noise_ratio(gt, pred, data_range=1.0)),
        "ssim_gt": float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0)),
        "lpips_gt": lpips_value,
        "l1_gt": float(np.mean(np.abs(gt - pred))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, default=Path(os.getenv("RESTORESTEER_DATA", "data/benchmark"))
    )
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--backend", choices=("qwen", "flux2"), default="qwen")
    p.add_argument("--variant", choices=run.VARIANTS, default="full")
    p.add_argument("--tasks", nargs="+", type=str.upper, choices=run.TASKS, default=run.TASKS)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-lpips", action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    dest = args.output / args.backend / args.variant
    model = None
    if not args.no_lpips:
        import lpips

        model = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval().requires_grad_(False)
    results = []
    for task in args.tasks:
        group = []
        for row in run.benchmark(task, args.limit):
            target = args.data / task / "GT" / (row["id"] + ".png")
            sample = dest / task / row["id"]
            prediction = sample / "final.png"
            info = json.loads((sample / "run.json").read_text())
            if (
                run.sha(target) != row["gt_sha256"]
                or run.sha(prediction) != info["sha256"]
                or info["signature"][2:]
                != [args.backend, args.variant, task, row["lq_sha256"], row["output_size"]]
            ):
                raise ValueError(f"Wrong input, reference or output for {sample}")
            with Image.open(prediction) as image, Image.open(target) as gt:
                metrics = paired_metrics(image, gt, model, args.device)
            group.append(dict(task=task, id=row["id"], **metrics))
        results.extend(group)
        print(
            task,
            len(group),
            {
                k: float(np.mean([row[k] for row in group]))
                for k, v in metrics.items()
                if v is not None
            },
        )
    tag = (
        "-".join(args.tasks)
        + "_"
        + str(args.limit or "all")
        + ("_no_lpips" if args.no_lpips else "")
    )
    with (dest / f"metrics_{tag}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
