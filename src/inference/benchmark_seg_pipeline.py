"""Măsoară YOLO26n-seg TensorRT FP32/FP16 și, opțional, referința PyTorch."""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import tensorrt as trt
import ultralytics

from benchmark_results import (Progress, atomic_file, export_results, output_lock,
                               read_prediction, save_json, sha256)
from seg_pipeline import ENGINE_DIR, PLATFORM_TAG, ROOT, RESULTS_DIR, SegmentationPipeline
from compare_seg_preprocessing import compare_instances

PREPROCESSING = "fused"
POSTPROCESSING = "fused"
OUTPUT_DIR = RESULTS_DIR / "benchmark" / f"pre_{PREPROCESSING}_post_{POSTPROCESSING}"
USB_FRAMES = ROOT / "data/video"
FRAMES_DIR = USB_FRAMES if USB_FRAMES.is_dir() else ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
SEQUENCE_ID = "video-msNEBxJE5PPDqenBM"
MAX_FRAMES = 150
WARMUP = 30
REPEATS = 3
MIB = 1024 ** 2

MODEL_DIR = ENGINE_DIR if PLATFORM_TAG == "windows" else ENGINE_DIR.parent
WEIGHTS = MODEL_DIR / "yolo26n-seg.pt"
ONNX = MODEL_DIR / "yolo26n-seg.onnx"


def get_frames(folder=FRAMES_DIR, sequence=SEQUENCE_ID, limit=MAX_FRAMES):
    pattern = re.compile(rf"^{re.escape(sequence)}-frame-(\d+)-")
    frames = []
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if path.is_file() and match and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            frames.append((int(match.group(1)), path))
    frames.sort()
    selected = frames[:limit]
    if len(selected) != limit:
        raise RuntimeError(f"{folder}: {len(selected)}/{limit} cadre gasite pentru {sequence}.")
    if len({number for number, _ in selected}) != limit:
        raise RuntimeError(f"Numere duplicate in secventa {sequence}.")
    return [path for _, path in selected]


class PyTorchReference:
    def __init__(self):
        from ultralytics import YOLO

        self.path = WEIGHTS
        self.model = YOLO(str(self.path), task="segment")
        # Aceeasi iesire raw ca in exportul ONNX, inclusiv pe versiuni mai vechi.
        if hasattr(self.model.model, "end2end"):
            self.model.model.end2end = False

    def run(self, image):
        start = time.perf_counter()
        result = self.model.predict(
            image, imgsz=640, rect=False, device=0, nms=None,
            conf=0.25, iou=0.7, max_det=300, retina_masks=False,
            save=False, verbose=False,
        )[0]
        torch.cuda.synchronize(0)
        timing = {"pipeline_wall_ms": (time.perf_counter() - start) * 1000}
        timing.update({f"{key}_ultralytics_ms": float(result.speed[key])
                       for key in ("preprocess", "inference", "postprocess")})
        return result.boxes.data, result.masks, None, timing


@torch.inference_mode()
def worker(backend, repeat, paths, output_dir, warmup):
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"OpenCV nu poate deschide {path}")
        images.append(image)
    if backend == "pytorch":
        pipeline = PyTorchReference()
    else:
        pipeline = SegmentationPipeline(backend, preprocessing=PREPROCESSING,
                                        postprocessing=POSTPROCESSING)
    print(f"Incalzire: {warmup} cadre. Masurare: {len(images)} cadre.", flush=True)
    for i in range(warmup):
        pipeline.run(images[i % len(images)])
    if backend == "pytorch":
        model = pipeline.model.predictor.model
        if model.fp16 or model.end2end:
            raise RuntimeError("Referinta PyTorch necesita FP32 si capul raw (cu NMS).")
    torch.cuda.reset_peak_memory_stats(0)
    process = psutil.Process()
    rss_peak = process.memory_info().rss
    rows = []
    for image in images:
        boxes, masks, _, timing = pipeline.run(image)
        rows.append(timing)
        rss_peak = max(rss_peak, process.memory_info().rss)
        del boxes, masks
    timings = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        timings[key] = {"mean": float(values.mean()), "median": float(np.median(values)),
                        "p95": float(np.percentile(values, 95))}
    memory = {
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(0) / MIB,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(0) / MIB,
        "process_rss_sampled_peak_mib": rss_peak / MIB,
    }
    if backend != "pytorch":
        context_bytes = getattr(pipeline.engine, "device_memory_size_v2", None)
        if context_bytes is None:
            context_bytes = pipeline.engine.device_memory_size
        memory.update(engine_file_mib=pipeline.path.stat().st_size / MIB,
                      trt_context_device_mib=context_bytes / MIB)
    report = {
        "backend": backend, "repeat": repeat, "frames": len(paths), "warmup": warmup,
        "timings_ms": timings, "pipeline_fps": 1000 / timings["pipeline_wall_ms"]["mean"],
        "memory": memory,
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                        "tensorrt": trt.__version__, "python": platform.python_version(),
                        "platform": platform.platform()},
        "artifact_sha256": sha256(pipeline.path),
        "frame_names": [path.name for path in paths], "samples_ms": rows,
    }
    folder = output_dir / backend
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / f"run_{repeat}.json", report)
    if repeat == 1:
        quality = folder / "predictions"
        quality.mkdir(exist_ok=True)
        print(f"Salvez {len(images)} predictii pentru {backend}...", flush=True)
        for index, image in enumerate(images):
            boxes, masks, _, _ = pipeline.run(image)
            if masks is None:
                mask_array = np.empty((0, 640, 640), dtype=bool)
            else:
                if backend == "pytorch":
                    masks = masks.data
                mask_array = masks.cpu().numpy().astype(bool, copy=False)
            if mask_array.shape != (len(boxes), 640, 640):
                raise RuntimeError(f"{backend}: forma mastilor nu corespunde intrarii 640x640.")
            with atomic_file(quality / f"frame_{index:04d}.npz") as stream:
                np.savez_compressed(stream, boxes=boxes.cpu().numpy(),
                                    masks=np.packbits(mask_array),
                                    mask_shape=np.array(mask_array.shape))
    print(f"{backend} run {repeat}: {report['pipeline_fps']:.2f} FPS, "
          f"{timings['pipeline_wall_ms']['mean']:.3f} ms", flush=True)


def compare_quality(paths, output_dir, reference, candidate, file_stem):
    reports = []
    with (output_dir / f"{file_stem}_details.txt").open("w", encoding="utf-8") as log:
        for index, path in enumerate(paths):
            results = []
            for backend in (reference, candidate):
                file = output_dir / backend / "predictions" / f"frame_{index:04d}.npz"
                results.append(read_prediction(file))
            with redirect_stdout(log):
                print(path.name)
                row = compare_instances(*results[0], *results[1])
            row["frame"] = path.name
            reports.append(row)
    pairs = [pair for report in reports for pair in report["measurements"]]
    summary = {
        f"{reference}_detections": sum(x["cpu_count"] for x in reports),
        f"{candidate}_detections": sum(x["gpu_count"] for x in reports),
        "matched_pairs": len(pairs),
        f"{reference}_unmatched": sum(len(x["unmatched_cpu"]) for x in reports),
        f"{candidate}_unmatched": sum(len(x["unmatched_gpu"]) for x in reports),
        "frames_with_unmatched": sum(bool(x["unmatched_cpu"] or x["unmatched_gpu"]) for x in reports),
    }
    if pairs:
        values = np.array(pairs)
        summary.update(mask_iou_mean=float(values[:, 1].mean()),
                       mask_iou_min=float(values[:, 1].min()),
                       box_iou_min=float(values[:, 0].min()),
                       score_difference_max=float(values[:, 2].max()))
    save_json(output_dir / f"{file_stem}.json", {
        "scope": "Prediction agreement without ground-truth labels",
        "matching": f"same class, greedy box IoU >= 0.5; cpu={reference}, gpu={candidate}",
        "summary": summary, "frames": reports,
    })
    return summary


def summarize_runs(output_dir, backend, repeats):
    runs = [json.loads((output_dir / backend / f"run_{i}.json").read_text(encoding="utf-8"))
            for i in range(1, repeats + 1)]
    wall = [row["timings_ms"]["pipeline_wall_ms"] for row in runs]
    mean_ms = float(np.median([row["mean"] for row in wall]))
    stage_times = {
        key: float(np.median([row["timings_ms"][key]["mean"] for row in runs]))
        for key in runs[0]["timings_ms"] if key != "pipeline_wall_ms"
    }
    summary = {
        "pipeline_mean_ms_median_of_runs": mean_ms,
        "pipeline_p95_ms_median_of_runs": float(np.median([row["p95"] for row in wall])),
        "pipeline_fps_from_median_latency": 1000 / mean_ms,
        "run_mean_latency_range_ms": [min(row["mean"] for row in wall),
                                      max(row["mean"] for row in wall)],
        "stage_mean_ms_median_of_runs": stage_times,
        "memory": {key: max(row["memory"][key] for row in runs) for key in runs[0]["memory"]},
        "artifact_sha256": runs[0]["artifact_sha256"],
    }
    if "inference_stream_ms" in stage_times:
        summary["inference_stream_mean_ms_median_of_runs"] = stage_times["inference_stream_ms"]
    return summary, runs[0]["environment"]


def make_session(args, paths):
    artifacts = {p: ENGINE_DIR / f"yolo26n-seg_{p}.engine" for p in ("fp32", "fp16")}
    if args.with_pytorch:
        artifacts["pytorch"] = WEIGHTS
    missing = [str(path) for path in (ONNX, *artifacts.values()) if not path.is_file()]
    if missing:
        raise SystemExit("Fisiere lipsa:\n" + "\n".join(missing))
    protocol = {"sequence": args.sequence, "repeats": args.repeats, "warmup": args.warmup,
                "imgsz": 640, "batch": 1, "conf": 0.25, "iou": 0.7, "max_det": 300,
                "tf32": False, "pytorch_head": "raw", "trt_preprocessing": PREPROCESSING,
                "trt_postprocessing": POSTPROCESSING, "backends": list(artifacts)}
    return {
        "protocol": protocol,
        "frame_manifest": [{"file": p.name, "sha256": sha256(p)} for p in paths],
        "onnx_sha256": sha256(ONNX),
        "artifacts": {name: sha256(path) for name, path in artifacts.items()},
        "versions": {"platform": platform.platform(), "python": platform.python_version(),
                     "torch": str(torch.__version__), "tensorrt": trt.__version__,
                     "ultralytics": ultralytics.__version__, "numpy": np.__version__, "opencv": cv2.__version__},
        "source": {p.relative_to(ROOT).as_posix(): sha256(p) for p in (ROOT / "src").rglob("*")
                   if p.suffix in (".cu", ".py") and p.is_file()},
    }


def run_jobs(args, progress, log):
    backends = progress.data["session"]["protocol"]["backends"]
    pytorch_failed = False
    for repeat in range(1, args.repeats + 1):
        # Rotirea ordinii distribuie efectul ordinii intre configuratii.
        offset = (repeat - 1) % len(backends)
        order = backends[offset:] + backends[:offset]
        for backend in order:
            if backend == "pytorch" and pytorch_failed:
                continue
            if progress.complete(backend, repeat):
                print(f"{backend} #{repeat} verificat, reutilizez.", flush=True)
                continue
            label = f"{backend} {repeat}/{args.repeats}"
            print(f"Pornesc {label}", flush=True)
            print(f"\n{datetime.now().isoformat()} {label}", file=log, flush=True)
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--worker", backend, str(repeat), "--sequence", args.sequence,
                       "--frames-dir", str(args.frames_dir), "--frames", str(args.frames),
                       "--warmup", str(args.warmup), "--output", str(progress.folder)]
            try:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                      encoding="utf-8", errors="replace") as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        print(line, end="", file=log, flush=True)
                    if proc.wait():
                        raise RuntimeError(f"{label} s-a oprit cu codul {proc.returncode}.")
                progress.record(backend, repeat)
            except Exception:
                if backend != "pytorch":
                    raise
                traceback.print_exc(file=log)
                log.flush()
                pytorch_failed = True
                print(f"PyTorch a esuat. Continui TensorRT. Detalii: {log.name}", flush=True)
    return pytorch_failed


def finish(args, paths, progress, pytorch_failed):
    output_dir = progress.folder
    session = progress.data["session"]
    protocol = session["protocol"].copy()
    if pytorch_failed:
        protocol["backends"] = ["fp32", "fp16"]
    backends = protocol["backends"]
    model_identity = {"onnx_sha256": session["onnx_sha256"]}
    if "pytorch" in backends:
        model_identity["weights_sha256"] = session["artifacts"]["pytorch"]
    print("Compar mastile si verific rezultatele...", flush=True)
    summary = {}
    for backend in backends:
        summary[backend], environment = summarize_runs(output_dir, backend, args.repeats)
    latency = {backend: row["pipeline_mean_ms_median_of_runs"]
               for backend, row in summary.items()}
    quality = compare_quality(paths, output_dir, "fp32", "fp16", "consistency")
    report = {
        "schema_version": 1,
        "environment": environment,
        "scope": "Batch 1: decoded image to GPU predictions, including H2D and synchronization; excludes decode, D2H, drawing and saving.",
        "timing": "PyTorch stage times are from Ultralytics; TensorRT stage times are CUDA stream events.",
        "memory_scope": "PyTorch peaks exclude TensorRT allocations. TRT context excludes engine weights and CUDA context. RSS is sampled and includes decoded input images.",
        "frames": len(paths), "repeats": args.repeats, "warmup": args.warmup,
        "preprocessing": PREPROCESSING, "postprocessing": POSTPROCESSING,
        "protocol": protocol,
        "frame_manifest": session["frame_manifest"], "model_identity": model_identity,
        "summary": summary, "pipeline_speedup_fp16_over_fp32": latency["fp32"] / latency["fp16"],
        "consistency": quality,
    }
    if "pytorch" in backends:
        report["pipeline_speedup_over_pytorch"] = {
            backend: latency["pytorch"] / latency[backend] for backend in ("fp32", "fp16")
        }
        report["consistency_vs_pytorch"] = {
            backend: compare_quality(paths, output_dir, "pytorch", backend,
                                     f"consistency_pytorch_{backend}")
            for backend in ("fp32", "fp16")
        }
    if pytorch_failed:
        report["status"] = "TensorRT only; requested PyTorch failed. See benchmark.log."
        export_results(progress, report, "summary_trt.json", "benchmark_trt.zip")
    else:
        export_results(progress, report, "summary.json", "benchmark.zip")
    for backend in backends:
        row = summary[backend]
        print(f"{backend}: {latency[backend]:.3f} ms, "
              f"p95 {row['pipeline_p95_ms_median_of_runs']:.3f} ms, "
              f"{row['pipeline_fps_from_median_latency']:.2f} FPS")
    print(f"Speedup FP16 vs FP32: {report['pipeline_speedup_fp16_over_fp32']:.3f}x")
    if pytorch_failed:
        raise SystemExit("TensorRT complet. PyTorch incomplet. Verifica benchmark.log si reia comanda.")
    print(f"Benchmark complet. Copiaza doar {output_dir / 'benchmark.zip'}")


def main(args, paths, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Secventa: {args.sequence}, {len(paths)} cadre. Rezultate: {output_dir}", flush=True)
    session = make_session(args, paths)
    with output_lock(output_dir):
        progress = Progress(output_dir, session)
        with (output_dir / "benchmark.log").open("a", encoding="utf-8") as log:
            try:
                pytorch_failed = run_jobs(args, progress, log)
                finish(args, paths, progress, pytorch_failed)
            except (Exception, KeyboardInterrupt):
                traceback.print_exc(file=log)
                print(f"Rulare intrerupta. Verifica {log.name} si reia aceeasi comanda.", flush=True)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark YOLO26n-seg")
    parser.add_argument("--with-pytorch", action="store_true", help="Adauga referinta PyTorch FP32.")
    parser.add_argument("--sequence", default=SEQUENCE_ID)
    parser.add_argument("--frames-dir", type=Path, default=FRAMES_DIR)
    parser.add_argument("--frames", type=int, default=MAX_FRAMES)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--output", type=Path, help="Director nou sau rulare compatibila de reluat.")
    parser.add_argument("--worker", nargs=2, metavar=("BACKEND", "RUN"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.frames, args.warmup, args.repeats) < 1:
        parser.error("--frames, --warmup si --repeats trebuie sa fie pozitive.")
    args.frames_dir = args.frames_dir.resolve()
    folder = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_with_pytorch") if args.with_pytorch else OUTPUT_DIR
    output_dir = (args.output or folder).resolve()
    paths = get_frames(args.frames_dir, args.sequence, args.frames)
    if args.worker:
        worker(args.worker[0], int(args.worker[1]), paths, output_dir, args.warmup)
    else:
        main(args, paths, output_dir)
