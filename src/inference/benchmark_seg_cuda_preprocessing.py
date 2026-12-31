"""Validează kernelul propriu și măsoară câștigul față de preprocesarea PyTorch.
Motorul, postprocesarea și stream-ul rămân aceleași: TensorRT FP32.
"""
import hashlib
import json
from contextlib import redirect_stdout

import cv2
import numpy as np
import torch

from seg_pipeline import ROOT, RESULTS_DIR, SegmentationPipeline
from flir_frames import get_frames
from compare_seg_preprocessing import compare_instances, save_mask_comparison
from preprocessing_seg_gpu import preprocess_gpu
from preprocessing_seg_fused import preprocess_fused, SOURCE

OUTPUT_DIR = RESULTS_DIR / "cuda_optimization/preprocessing"
WARMUP = 30
REPEATS = 3


@torch.inference_mode()
def main():
    pipeline = SegmentationPipeline("fp32")
    functions = {"torch": preprocess_gpu, "fused": preprocess_fused}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_frames()
    images = [cv2.imread(str(path)) for path in paths]
    if any(x is None for x in images):
        raise RuntimeError("Nu putem citi secvența.")

    # Exercităm marginile: dimensiuni impare, upscale, fără resize,
    # imagine îngustă și imagini cu valori constante.
    rng = np.random.default_rng(42)
    samples = [rng.integers(0, 256, size=shape, dtype=np.uint8) for shape in
               ((1, 1, 3), (13, 27, 3), (641, 479, 3), (640, 640, 3),
                (768, 1024, 3), (1024, 1224, 3), (1, 2000, 3), (2000, 1, 3))]
    samples += [np.full((33, 49, 3), value, np.uint8) for value in (0, 114, 255)]
    synthetic = []
    with torch.cuda.stream(pipeline.stream):
        for image in samples:
            reference, geometry = preprocess_gpu(image)
            candidate, candidate_geometry = preprocess_fused(image)
            difference = (reference - candidate).abs()
            maximum = difference.max().item()
            assert geometry == candidate_geometry
            assert candidate.is_contiguous() and candidate.dtype == torch.float32
            assert torch.isfinite(candidate).all().item()
            assert 0 <= candidate.min().item() <= candidate.max().item() <= 1
            if maximum > 1 / 255 + 1e-6:
                raise RuntimeError(f"Diferență prea mare pentru {image.shape}: {maximum}")
            synthetic.append({"shape": list(image.shape), "max_difference": maximum})
    print(f"Teste sintetice: {len(synthetic)} OK", flush=True)

    runs = {key: [] for key in functions}
    for repeat in range(REPEATS):
        order = ("torch", "fused") if repeat % 2 == 0 else ("fused", "torch")
        for mode in order:
            pipeline.preprocess = functions[mode]
            for i in range(WARMUP):
                pipeline.run(images[i % len(images)])
            rows = []
            for image in images:
                boxes, masks, _, timing = pipeline.run(image)
                rows.append(timing)
                del boxes, masks
            statistics = {}
            for key in rows[0]:
                values = np.array([x[key] for x in rows])
                statistics[key] = {"mean": float(values.mean()),
                                   "median": float(np.median(values)),
                                   "p95": float(np.percentile(values, 95))}
            runs[mode].append({"repeat": repeat + 1, "statistics": statistics, "samples": rows})
            print(f"{mode} run {repeat + 1}: preprocess "
                  f"{statistics['preprocess_stream_ms']['mean']:.3f} ms, pipeline "
                  f"{statistics['pipeline_wall_ms']['mean']:.3f} ms", flush=True)

    comparisons = []
    worst_mask_iou = float("inf")
    worst_frame = None
    with (OUTPUT_DIR / "details.txt").open("w", encoding="utf-8") as log:
        for index, (path, image) in enumerate(zip(paths, images)):
            with torch.cuda.stream(pipeline.stream):
                reference, geometry = preprocess_gpu(image)
                candidate, candidate_geometry = preprocess_fused(image)
                difference = (reference - candidate).abs()
                input_max = difference.max().item()
                input_mean = difference.mean().item()
                if geometry != candidate_geometry or input_max > 1 / 255 + 1e-6:
                    raise RuntimeError(f"Preprocesare neconformă: {path.name}")
            outputs = []
            for mode in ("torch", "fused"):
                pipeline.preprocess = functions[mode]
                boxes, masks, _, _ = pipeline.run(image)
                outputs.append((boxes.cpu().numpy(), masks.cpu().numpy()))
            with redirect_stdout(log):
                print(path.name)
                comparison = compare_instances(*outputs[0], *outputs[1])
            comparison.update(frame=path.name, input_max_difference=input_max,
                              input_mean_difference=input_mean)
            comparisons.append(comparison)
            pairs = comparison["measurements"]
            if pairs and min(x[1] for x in pairs) < worst_mask_iou:
                worst_mask_iou = min(x[1] for x in pairs)
                worst_frame = path.name
                with redirect_stdout(log):
                    save_mask_comparison(image, *outputs[0], *outputs[1],
                                         output_dir=OUTPUT_DIR / "worst_mask_frame")
            if (index + 1) % 50 == 0:
                print(f"Validare: {index + 1}/{len(paths)}", flush=True)

    summary = {}
    for mode in functions:
        wall = float(np.median([r["statistics"]["pipeline_wall_ms"]["mean"] for r in runs[mode]]))
        pre = float(np.median([r["statistics"]["preprocess_stream_ms"]["mean"] for r in runs[mode]]))
        summary[mode] = {"pipeline_ms": wall, "preprocess_stream_ms": pre, "pipeline_fps": 1000 / wall}
    pairs = [row for frame in comparisons for row in frame["measurements"]]
    quality = {"matched_pairs": len(pairs),
               "torch_unmatched": sum(len(x["unmatched_cpu"]) for x in comparisons),
               "fused_unmatched": sum(len(x["unmatched_gpu"]) for x in comparisons),
               "frames_with_unmatched": sum(bool(x["unmatched_cpu"] or x["unmatched_gpu"]) for x in comparisons),
               "input_max_difference": max(x["input_max_difference"] for x in comparisons),
               "worst_mask_frame": worst_frame}
    if pairs:
        values = np.asarray(pairs)
        quality.update(mask_iou_mean=float(values[:, 1].mean()), mask_iou_min=float(values[:, 1].min()),
                       coordinate_difference_max=float(values[:, 3].max()))
    report = {"engine": pipeline.path.relative_to(ROOT).as_posix(), "gpu": torch.cuda.get_device_name(0),
              "torch_version": torch.__version__, "kernel_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "settings": {"frames": len(paths), "repeats": REPEATS, "warmup": WARMUP,
                           "precision": "fp32", "compile_fmad": False, "tf32": False},
              "scope": "H2D and full GPU pipeline; excludes image decode, D2H, drawing and saving. CUDA stage events include host/stream gaps. Compilation excluded by warmup.",
              "matching_labels": "cpu=PyTorch preprocessing, gpu=fused CUDA preprocessing",
              "summary": summary,
              "preprocess_speedup": summary["torch"]["preprocess_stream_ms"] / summary["fused"]["preprocess_stream_ms"],
              "pipeline_speedup": summary["torch"]["pipeline_ms"] / summary["fused"]["pipeline_ms"],
              "quality": quality, "synthetic_checks": synthetic, "runs": runs, "frames": comparisons}
    (OUTPUT_DIR / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("summary", "preprocess_speedup", "pipeline_speedup", "quality")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
