"""Izolează postprocesarea: aceeași ieșire TensorRT pentru CPU și CUDA."""
import json
import re
from contextlib import redirect_stdout

import cv2
import numpy as np
import torch
import tensorrt as trt

from compare_seg_preprocessing import (
    ROOT, IMAGE_PATH, preprocess_cpu, run_engine,
    compare_instances, save_mask_comparison,
)
from postprocessing_seg import postprocess_seg, postprocess_seg_gpu
from seg_pipeline import ENGINE_DIR, RESULTS_DIR
ENGINE_PATH = ENGINE_DIR / "yolo26n-seg_fp32.engine"

FRAMES_DIR = ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
SEQUENCE_ID = "video-RMxN6a4CcCeLGu4tA"
MAX_FRAMES = 150
OUTPUT_DIR = RESULTS_DIR / "postprocessing/fp32_fused"


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nu este disponibilă.")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False

    pattern = re.compile(rf"^{re.escape(SEQUENCE_ID)}-frame-(\d+)-")
    sequence = []
    for path in FRAMES_DIR.iterdir():
        match = pattern.match(path.name)
        if match and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            sequence.append((int(match.group(1)), path))
    sequence.sort(key=lambda item: item[0])
    sequence = sequence[:MAX_FRAMES]
    if len(sequence) != MAX_FRAMES:
        raise RuntimeError(f"Sunt necesare {MAX_FRAMES} cadre.")
    frames = [("image", IMAGE_PATH)] + [("sequence", p) for _, p in sequence]

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(ENGINE_PATH.read_bytes())
    if engine is None:
        raise RuntimeError("Motorul nu poate fi încărcat.")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Contextul nu poate fi creat.")
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(device=0))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    worst_iou = float("inf")
    worst_frame = None

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Motor: {ENGINE_PATH.name}; postprocesare CPU vs CUDA", flush=True)
    with (OUTPUT_DIR / "details.txt").open("w", encoding="utf-8") as log:
        for index, (group, path) in enumerate(frames):
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            array, _, _ = preprocess_cpu(image)
            with torch.cuda.stream(stream):
                tensor = torch.from_numpy(array).to("cuda:0")
                outputs = run_engine(engine, context, tensor, return_cpu=False)
                gpu_boxes_tensor, gpu_masks_tensor = postprocess_seg_gpu(
                    outputs, image.shape[:2], implementation="fused"
                )
                if not gpu_boxes_tensor.is_cuda or not gpu_masks_tensor.is_cuda:
                    raise RuntimeError("Postprocesarea nu a rămas pe CUDA.")
                stream.synchronize()
                # Transferuri doar pentru verificare și vizualizare.
                cpu_outputs = {name: value.cpu().numpy() for name, value in outputs.items()}
                gpu_boxes = gpu_boxes_tensor.cpu().numpy()
                gpu_masks = gpu_masks_tensor.cpu().numpy()
            if not all(np.isfinite(x).all() for x in cpu_outputs.values()):
                raise RuntimeError(f"Ieșire NaN/Inf: {path.name}")
            cpu_boxes, cpu_masks = postprocess_seg(cpu_outputs, image.shape[:2])
            with redirect_stdout(log):
                print(f"\nCadru: {path.name}")
                result = compare_instances(cpu_boxes, cpu_masks, gpu_boxes, gpu_masks)
            result.update(frame=path.name, group=group)
            reports.append(result)
            values = result["measurements"]
            if group == "image":
                with redirect_stdout(log):
                    save_mask_comparison(image, cpu_boxes, cpu_masks, gpu_boxes, gpu_masks,
                                         output_dir=OUTPUT_DIR / "image")
            elif values and min(x[1] for x in values) < worst_iou:
                worst_iou = min(x[1] for x in values)
                worst_frame = path.name
                with redirect_stdout(log):
                    save_mask_comparison(image, cpu_boxes, cpu_masks, gpu_boxes, gpu_masks,
                                         output_dir=OUTPUT_DIR / "worst_mask_frame")
            if group == "sequence" and index % 25 == 0:
                print(f"Cadre secvență: {index}/{MAX_FRAMES}", flush=True)

    summaries = {}
    for group in ("image", "sequence"):
        selected = [x for x in reports if x["group"] == group]
        rows = [row for x in selected for row in x["measurements"]]
        summary = {
            "frames": len(selected),
            "cpu_detections": sum(x["cpu_count"] for x in selected),
            "gpu_detections": sum(x["gpu_count"] for x in selected),
            "matched_pairs": len(rows),
            "unmatched_cpu": sum(len(x["unmatched_cpu"]) for x in selected),
            "unmatched_gpu": sum(len(x["unmatched_gpu"]) for x in selected),
            "frames_with_unmatched": sum(bool(x["unmatched_cpu"] or x["unmatched_gpu"]) for x in selected),
        }
        if rows:
            values = np.asarray(rows)
            summary.update(box_iou_min=float(values[:, 0].min()),
                           mask_iou_mean=float(values[:, 1].mean()),
                           mask_iou_min=float(values[:, 1].min()),
                           score_difference_max=float(values[:, 2].max()),
                           coordinate_difference_max=float(values[:, 3].max()))
        summaries[group] = summary
    report = {
        "engine": str(ENGINE_PATH), "tensorrt": trt.__version__,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "settings": {"same_raw_outputs": True, "preprocessing": "cpu",
                     "precision": "fp32", "conf": 0.25, "nms_iou": 0.7,
                     "matching_iou": 0.5, "max_det": 300, "tf32": False,
                     "mask_space": "640x640 with padding"},
        "summary": summaries, "worst_mask_frame": worst_frame, "frames": reports,
    }
    report_path = OUTPUT_DIR / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                           encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)
    print(f"Raport: {report_path}", flush=True)


if __name__ == "__main__":
    main()
