from pathlib import Path
import sys
import time

import json
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src/inference"))
from flir_frames import get_frames
from model_config import RGB

BACKEND = "tensorrt_fp32"
MODEL_PATH = RGB.backend_paths()[BACKEND]
FRAMES_DIR = ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
SEQUENCE_ID = "video-RMxN6a4CcCeLGu4tA"
OUTPUT_DIR = RGB.results / "inference/sequence_inference"
MAX_FRAMES = 150
OUTPUT_FPS = 20.0


def main():
    if not FRAMES_DIR.exists():
        raise FileNotFoundError(FRAMES_DIR)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = get_frames(FRAMES_DIR, SEQUENCE_ID, MAX_FRAMES)

    print(f"Sequence: {SEQUENCE_ID}")
    print(f"Selected frames: {len(frames)}")

    first_frame = cv2.imread(str(frames[0]))

    if first_frame is None:
        raise RuntimeError("Nu pot citi primul cadru.")

    height, width = first_frame.shape[:2]

    output_path = OUTPUT_DIR / f"flir_rgb_{BACKEND}.mp4"
    predictions_path = OUTPUT_DIR / f"flir_rgb_{BACKEND}.json"
    predictions = []

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        OUTPUT_FPS,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Nu pot crea fisierul MP4.")

    device = "cpu" if BACKEND == "onnx" else 0
    print(f"Backend: {BACKEND}")
    print(f"Device: {device}")

    model = YOLO(str(MODEL_PATH), task=RGB.task)

    settings = dict(imgsz=640, rect=False, conf=0.25, iou=0.7, max_det=300)
    total_inference_time = 0.0
    processed_frames = 0

    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))

            if frame is None:
                raise RuntimeError(f"Nu pot citi cadrul: {frame_path.name}")

            if device != "cpu":
                torch.cuda.synchronize(device)

            start = time.perf_counter()

            result = model.predict(frame, **settings, device=device, data="coco.yaml",
                                   nms=None, verbose=False, save=False)[0]
            if device != "cpu":
                torch.cuda.synchronize(device)

            elapsed = time.perf_counter() - start
            total_inference_time += elapsed

            detections = []

            for box in result.boxes:
                class_id = int(box.cls.item())

                detections.append({
                    "class_id": class_id,
                    "class_name": result.names[class_id],
                    "confidence": float(box.conf.item()),
                    "xyxy": box.xyxy[0].cpu().tolist(),
                })

            predictions.append({
                "frame": frame_path.name,
                "detections": detections,
            })

            annotated = result.plot()

            fps = 1.0 / elapsed if elapsed > 0 else 0.0

            cv2.putText(
                annotated,
                f"Processing FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            writer.write(annotated)
            processed_frames += 1

            if processed_frames % 25 == 0:
                print(f"Processed {processed_frames} frames")

    finally:
        writer.release()

    report = {
        "backend": BACKEND,
        "sequence": SEQUENCE_ID,
        "device": device,
        "settings": settings,
        "processed_frames": processed_frames,
        "frames": predictions,
    }

    predictions_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"Predicții salvate: {predictions_path}")

    average_fps = (
        processed_frames / total_inference_time
        if total_inference_time > 0 else 0
    )

    print(f"\nProcessed frames: {processed_frames}")
    print(f"Average predict FPS: {average_fps:.2f}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
