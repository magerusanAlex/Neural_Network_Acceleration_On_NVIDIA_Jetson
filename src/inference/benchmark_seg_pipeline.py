"""Trei repetări FP32/FP16 în procese separate, apoi comparație de consistență."""
import hashlib
import json
import platform
import re
import subprocess
import sys
from contextlib import redirect_stdout

import cv2
import numpy as np
import psutil
import torch
import tensorrt as trt

from seg_pipeline import ROOT, RESULTS_DIR, SegmentationPipeline
from compare_seg_preprocessing import compare_instances

PREPROCESSING = "fused"
POSTPROCESSING = "fused"
OUTPUT_DIR = RESULTS_DIR / "benchmark" / f"pre_{PREPROCESSING}_post_{POSTPROCESSING}"
FRAMES_DIR = ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
SEQUENCE_ID = "video-RMxN6a4CcCeLGu4tA"
MAX_FRAMES = 150
WARMUP = 30
REPEATS = 3
MIB = 1024 ** 2


def get_frames():
    pattern = re.compile(rf"^{re.escape(SEQUENCE_ID)}-frame-(\d+)-")
    frames = []
    for path in FRAMES_DIR.iterdir():
        match = pattern.match(path.name)
        if match and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            frames.append((int(match.group(1)), path))
    frames.sort(key=lambda item: item[0])
    paths = [path for _, path in frames[:MAX_FRAMES]]
    if len(paths) != MAX_FRAMES:
        raise RuntimeError(f"Sunt necesare {MAX_FRAMES} cadre.")
    return paths


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


@torch.inference_mode()
def worker(precision, repeat):
    paths = get_frames()
    images = [cv2.imread(str(path)) for path in paths]
    if any(image is None for image in images):
        raise RuntimeError("Nu putem citi toate imaginile.")
    pipeline = SegmentationPipeline(precision, preprocessing=PREPROCESSING, postprocessing=POSTPROCESSING)
    for i in range(WARMUP):
        pipeline.run(images[i % len(images)])
    torch.cuda.reset_peak_memory_stats(0)
    process = psutil.Process()
    rss_peak = process.memory_info().rss
    rows = []
    for image in images:
        boxes, masks, _, timing = pipeline.run(image)
        rows.append(timing)
        # Mostră în afara ferestrei cronometrate; nu e vârful exact RSS.
        rss_peak = max(rss_peak, process.memory_info().rss)
        del boxes, masks
    timings = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        timings[key] = {"mean": float(values.mean()), "median": float(np.median(values)),
                        "p95": float(np.percentile(values, 95))}
    report = {
        "precision": precision, "preprocessing": PREPROCESSING, "postprocessing": POSTPROCESSING, "repeat": repeat, "frames": len(paths),
        "warmup": WARMUP, "timings_ms": timings,
        "pipeline_fps": 1000 / timings["pipeline_wall_ms"]["mean"],
        "memory": {
            "engine_file_mib": pipeline.path.stat().st_size / MIB,
            "trt_context_device_mib": pipeline.engine.device_memory_size_v2 / MIB,
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(0) / MIB,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(0) / MIB,
            "process_rss_sampled_peak_mib": rss_peak / MIB,
        },
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "tensorrt": trt.__version__, "python": platform.python_version(),
                        "platform": platform.platform()},
        "engine_sha256": hashlib.sha256(pipeline.path.read_bytes()).hexdigest(),
        "frame_names": [path.name for path in paths], "samples_ms": rows,
    }
    folder = OUTPUT_DIR / precision
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / f"run_{repeat}.json", report)
    # Calitatea se colectează într-o trecere separată, în afara benchmarkului.
    if repeat == 1:
        quality = folder / "predictions"
        quality.mkdir(exist_ok=True)
        for index, image in enumerate(images):
            boxes, masks, _, _ = pipeline.run(image)
            mask_array = masks.cpu().numpy()
            np.savez_compressed(quality / f"frame_{index:04d}.npz",
                                boxes=boxes.cpu().numpy(),
                                masks=np.packbits(mask_array, axis=None),
                                mask_shape=np.array(mask_array.shape))
    print(f"{precision} run {repeat}: {report['pipeline_fps']:.2f} FPS, "
          f"{timings['pipeline_wall_ms']['mean']:.3f} ms", flush=True)


def compare_quality(paths):
    reports = []
    with (OUTPUT_DIR / "consistency_details.txt").open("w", encoding="utf-8") as log:
        for index, path in enumerate(paths):
            results = []
            for precision in ("fp32", "fp16"):
                file = OUTPUT_DIR / precision / "predictions" / f"frame_{index:04d}.npz"
                with np.load(file) as data:
                    shape = tuple(int(x) for x in data["mask_shape"])
                    masks = np.unpackbits(data["masks"], count=int(np.prod(shape)))
                    results.append((data["boxes"].copy(), masks.reshape(shape).astype(bool)))
            with redirect_stdout(log):
                print(path.name)
                row = compare_instances(*results[0], *results[1])
            row["frame"] = path.name
            reports.append(row)
    pairs = [pair for report in reports for pair in report["measurements"]]
    summary = {
        "fp32_detections": sum(x["cpu_count"] for x in reports),
        "fp16_detections": sum(x["gpu_count"] for x in reports),
        "matched_pairs": len(pairs),
        "fp32_unmatched": sum(len(x["unmatched_cpu"]) for x in reports),
        "fp16_unmatched": sum(len(x["unmatched_gpu"]) for x in reports),
        "frames_with_unmatched": sum(bool(x["unmatched_cpu"] or x["unmatched_gpu"]) for x in reports),
    }
    if pairs:
        values = np.array(pairs)
        summary.update(mask_iou_mean=float(values[:, 1].mean()),
                       mask_iou_min=float(values[:, 1].min()),
                       box_iou_min=float(values[:, 0].min()),
                       score_difference_max=float(values[:, 2].max()))
    save_json(OUTPUT_DIR / "consistency.json", {
        "scope": "FP16 versus FP32 consistency, NOT ground-truth accuracy",
        "matching": "same class, greedy box IoU >= 0.5; cpu labels mean FP32, gpu labels mean FP16",
        "summary": summary, "frames": reports})
    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_frames()
    # Alternăm ordinea pentru a reduce efectul ordinii și al încălzirii.
    for repeat in range(1, REPEATS + 1):
        order = ("fp32", "fp16") if repeat % 2 else ("fp16", "fp32")
        for precision in order:
            subprocess.run([sys.executable, "-u", __file__, "--worker", precision, str(repeat)],
                           check=True)
    summary = {}
    for precision in ("fp32", "fp16"):
        runs = [json.loads((OUTPUT_DIR / precision / f"run_{i}.json").read_text())
                for i in range(1, REPEATS + 1)]
        latency = [x["timings_ms"]["pipeline_wall_ms"]["mean"] for x in runs]
        summary[precision] = {
            "pipeline_mean_ms_median_of_runs": float(np.median(latency)),
            "pipeline_fps_from_median_latency": 1000 / float(np.median(latency)),
            "run_mean_latency_range_ms": [min(latency), max(latency)],
            "inference_stream_mean_ms_median_of_runs": float(np.median([
                x["timings_ms"]["inference_stream_ms"]["mean"] for x in runs])),
            "memory": {key: max(x["memory"][key] for x in runs) for key in runs[0]["memory"]},
        }
    speedup = (summary["fp32"]["pipeline_mean_ms_median_of_runs"] /
               summary["fp16"]["pipeline_mean_ms_median_of_runs"])
    quality = compare_quality(paths)
    report = {
        "scope": "Batch 1, serialized GPU pipeline with H2D; excludes decode, D2H, drawing and saving",
        "timing": "wall time includes synchronization; CUDA event stage times include stream idle gaps",
        "memory_scope": "PyTorch peaks exclude TensorRT allocations; TRT context excludes weights/CUDA context. RSS sampled, includes preloaded images. Do not sum as total VRAM.",
        "frames": MAX_FRAMES, "repeats": REPEATS, "warmup": WARMUP,
        "preprocessing": PREPROCESSING, "postprocessing": POSTPROCESSING,
        "summary": summary, "pipeline_speedup_fp16_over_fp32": speedup,
        "consistency": quality,
    }
    save_json(OUTPUT_DIR / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        main()
