import json
import re
from contextlib import redirect_stdout

import cv2
import numpy as np
import torch
import tensorrt as trt

from compare_seg_preprocessing import (
    ROOT,
    ENGINE_PATH,
    preprocess_cpu,
    preprocess_gpu,
    run_engine,
    postprocess_seg,
    compare_instances,
    save_mask_comparison,
)

FRAMES_DIR = ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
SEQUENCE_ID = "video-RMxN6a4CcCeLGu4tA"
MAX_FRAMES = 150

OUTPUT_DIR = (
    ROOT / "results/yolo26/segment/preprocessing/sequence_fp32"
)


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nu este disponibilă.")

    torch.cuda.set_device(0)

    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(ENGINE_PATH)

    if not FRAMES_DIR.is_dir():
        raise FileNotFoundError(FRAMES_DIR)

    pattern = re.compile(
        rf"^{re.escape(SEQUENCE_ID)}-frame-(\d+)-"
    )

    numbered_frames = []

    for path in FRAMES_DIR.iterdir():
        match = pattern.match(path.name)
        if match and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            numbered_frames.append((int(match.group(1)), path))

    numbered_frames.sort(key=lambda item: item[0])
    frames = numbered_frames[:MAX_FRAMES]

    if len(frames) != MAX_FRAMES:
        raise RuntimeError(
            f"Am găsit {len(frames)} cadre; sunt necesare {MAX_FRAMES}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(ENGINE_PATH.read_bytes())

    if engine is None:
        raise RuntimeError("Nu putem încărca motorul.")

    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Nu putem crea contextul TensorRT.")

    # Preprocesarea și inferența vor folosi același stream separat.
    # run_engine sincronizează stream-ul înainte să returneze.
    stream = torch.cuda.Stream(device=0)
    stream.wait_stream(torch.cuda.current_stream(device=0))

    frame_reports = []
    all_measurements = []
    worst_frame = None
    worst_mask_iou = float("inf")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Secvență: {SEQUENCE_ID}")
    print(f"Cadre selectate: {len(frames)}")

    log_path = OUTPUT_DIR / "details.txt"

    with log_path.open("w", encoding="utf-8") as log:
        for index, (frame_number, path) in enumerate(frames, start=1):
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Nu putem citi: {path}")

            cpu_array, _, cpu_geometry = preprocess_cpu(image)

            with torch.cuda.stream(stream):
                cpu_input = torch.from_numpy(cpu_array).to("cuda:0")
                gpu_input, gpu_geometry = preprocess_gpu(image)

                if cpu_geometry != gpu_geometry:
                    raise RuntimeError(f"Geometrie diferită: {path.name}")

                cpu_outputs = run_engine(engine, context, cpu_input)
                gpu_outputs = run_engine(engine, context, gpu_input)

            for outputs in (cpu_outputs, gpu_outputs):
                if not all(np.isfinite(x).all() for x in outputs.values()):
                    raise RuntimeError(f"Ieșire NaN/Inf: {path.name}")

            cpu_boxes, cpu_masks = postprocess_seg(
                cpu_outputs, image.shape[:2]
            )
            gpu_boxes, gpu_masks = postprocess_seg(
                gpu_outputs, image.shape[:2]
            )

            # Păstrăm detaliile în fișier, fără sute de linii în terminal.
            with redirect_stdout(log):
                print(f"\nCADRU: {path.name}")
                comparison = compare_instances(
                    cpu_boxes, cpu_masks,
                    gpu_boxes, gpu_masks,
                )

            if comparison is None:
                raise RuntimeError(
                    "Adaugă return-ul în compare_instances."
                )

            comparison["frame"] = path.name
            comparison["frame_number"] = frame_number

            frame_reports.append(comparison)
            measurements = comparison["measurements"]
            all_measurements.extend(measurements)

            if measurements:
                frame_min = min(row[1] for row in measurements)

                if frame_min < worst_mask_iou:
                    worst_mask_iou = frame_min
                    worst_frame = path.name

                    # Suprascriem doar imaginile dedicate celui mai
                    # slab cadru; la final rămâne minimul global.
                    with redirect_stdout(log):
                        save_mask_comparison(
                            image,
                            cpu_boxes,
                            cpu_masks,
                            gpu_boxes,
                            gpu_masks,
                            output_dir=OUTPUT_DIR / "worst_mask_frame",
                        )

            if index % 25 == 0:
                print(f"Procesate: {index}/{len(frames)}")

    unmatched_frames = [
        item["frame"]
        for item in frame_reports
        if item["unmatched_cpu"] or item["unmatched_gpu"]
    ]

    summary = {
        "processed_frames": len(frame_reports),
        "cpu_detections": sum(x["cpu_count"] for x in frame_reports),
        "gpu_detections": sum(x["gpu_count"] for x in frame_reports),
        "matched_pairs": len(all_measurements),
        "unmatched_cpu": sum(
            len(x["unmatched_cpu"]) for x in frame_reports
        ),
        "unmatched_gpu": sum(
            len(x["unmatched_gpu"]) for x in frame_reports
        ),
        "frames_with_unmatched": len(unmatched_frames),
        "unmatched_frame_names": unmatched_frames,
        "worst_mask_frame": worst_frame,
    }

    if all_measurements:
        values = np.asarray(all_measurements)
        summary.update({
            "box_iou_min": float(values[:, 0].min()),
            # Media tuturor perechilor, nu media mediilor pe cadre.
            "mask_iou_mean": float(values[:, 1].mean()),
            "mask_iou_min": float(values[:, 1].min()),
            "score_difference_max": float(values[:, 2].max()),
            "coordinate_difference_max": float(values[:, 3].max()),
        })

    report = {
        "sequence": SEQUENCE_ID,
        "engine": str(ENGINE_PATH),
        "gpu": torch.cuda.get_device_name(0),
        "tensorrt": trt.__version__,
        "settings": {
            "imgsz": 640,
            "confidence": 0.25,
            "nms_iou": 0.7,
            "matching_box_iou": 0.5,
            "max_det": 300,
            "mask_space": "640x640, cu margini",
            "postprocessing_device": "cpu",
        },
        "summary": summary,
        "frames": frame_reports,
    }

    report_path = OUTPUT_DIR / "comparison.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print("\n--- REZUMAT SECVENȚĂ ---")
    for key, value in summary.items():
        if key != "unmatched_frame_names":
            print(f"{key}: {value}")

    print(f"\nRaport: {report_path}")
    print(f"Detalii: {log_path}")


if __name__ == "__main__":
    main()