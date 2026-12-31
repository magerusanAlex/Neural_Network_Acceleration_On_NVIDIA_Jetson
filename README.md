# YOLO26 instance segmentation on NVIDIA Jetson

This project compares PyTorch FP32 with TensorRT FP32 and FP16 for traffic scenes from FLIR ADAS v2. Each detected object gets its own class, confidence score, bounding box and binary mask. The same CUDA pipeline runs the original COCO model on RGB images and a fine-tuned model on thermal images.

## How a frame becomes a set of masks

1. [Preprocessing](src/cuda/letterbox_rgb_chw.cu) resizes and pads a decoded image to 640 × 640, reorders the channels and normalizes the pixels in a single CUDA kernel.
2. [TensorRT inference](src/inference/seg_pipeline.py) runs on the same CUDA stream. The engine reuses its output buffers across frames.
3. [Postprocessing](src/postprocessing/postprocessing_seg.py) filters candidates, runs class-aware NMS and combines 32 coefficients per detection with the mask prototypes. A [second kernel](src/cuda/resize_threshold_crop.cu) resizes, thresholds and crops each mask.

| Model option | Classes | Raw predictions | Mask prototypes |
|---|---|---|---|
| `rgb` (default) | 80 COCO classes | 1 × 116 × 8400 | 1 × 32 × 160 × 160 |
| `thermal` | bicycle, car, motorcycle, person, traffic light | 1 × 41 × 8400 | 1 × 32 × 160 × 160 |

The prediction width is **4 box coordinates + class scores + 32 mask coefficients**. The [model configuration](src/inference/model_config.py) defines the output shapes and class order. The pipeline checks the shapes when it loads an engine.

## Local setup

Use Python with CUDA-enabled PyTorch and torchvision, TensorRT 10, Ultralytics, OpenCV, NumPy, Pillow and psutil. ONNX export also requires ONNX and the Ultralytics export dependencies. On Jetson, use versions compatible with the installed JetPack. The [WSL setup script](scripts/setup_wsl.sh) creates an isolated environment for x86 development. To reuse an existing WSL interpreter, set `YOLO_PYTHON` to its full path when using [run_wsl.sh](scripts/run_wsl.sh).

Keep the following files locally. The repository excludes model binaries and dataset images.

| Option | Weights | Directories under `data/raw/flir_adas_v2/` |
|---|---|---|
| RGB | `models/yolo26/segment/yolo26n-seg.pt` | `images_rgb_val/data`, `video_rgb_test/data` |
| Thermal | `models/yolo26/thermal/yolo_thermal.pt` | `video_thermal_test/data` |

For thermal inference use the 8-bit JPG frames. OpenCV reads the grayscale images as three channels, matching training. See [training and evaluation](training/README.md) for the fine-tuning procedure.

## Run on a target GPU

Run commands from the repository root. Replace `thermal` with `rgb` to switch models. Export ONNX once, copy the same PT and ONNX files to the target, then build each engine on the target GPU.

```bash
python scripts/onnx_export.py --model thermal
python scripts/check_jetson.py --model thermal
python scripts/build_engine.py --model thermal --precision fp32
python scripts/build_engine.py --model thermal --precision fp16
python src/inference/seg_pipeline.py --model thermal --precision fp16
```

The check compares available reference hashes for the model and frames, then runs CUDA NMS and both kernels. A locally retrained model or a fresh ONNX export may have different hashes. Use the original artifacts for direct cross-device comparisons. The image command accepts `--image` and `--output-dir`.

For a live comparison on three sequences, run `python scripts/demo.py --model thermal`. Press Space to pause or Esc to stop. Use `--record` for MP4 output or `--no-video` for timing only. Results go to `~/demo_yolo26/` by default.

## Reproducible benchmarks

```bash
python src/inference/benchmark_seg_pipeline.py --model thermal --with-pytorch --output results/benchmark_thermal
python scripts/compare_seg_benchmarks.py benchmarks/thermal_gtx1650.json results/benchmark_thermal/benchmark.zip
```

Each backend runs three times with 30 warm-up frames and 150 measured frames per run at batch size 1. Timing starts with a decoded frame and ends after GPU synchronization. It includes the host-to-device transfer and excludes disk I/O, rendering and saving predictions. FPS is 1000 divided by the median of the three mean latencies in milliseconds.

Repeat the same command after an interruption. A change to the model, inputs, code, environment or settings requires a new output directory. If only the PyTorch run fails, `benchmark_trt.zip` still supports a TensorRT comparison.

## GTX 1650 results

| Input | PyTorch FP32 | TensorRT FP32 | TensorRT FP16 |
|---|---:|---:|---:|
| [RGB](benchmarks/pc_gtx1650.json) | 21.74 ms · 45.99 FPS | 10.76 ms · 92.95 FPS | 8.26 ms · 121.04 FPS |
| [Thermal](benchmarks/thermal_gtx1650.json) | 28.77 ms · 34.76 FPS | 13.57 ms · 73.71 FPS | 9.15 ms · 109.32 FPS |

On the thermal sequence, TensorRT FP16 delivered 3.15× the throughput of PyTorch FP32. TensorRT FP32 matched all 166 PyTorch masks pixel for pixel. FP16 matched 164 instances with 99.33% mean mask IoU and missed two detections relative to FP32.

The RGB reference uses frames 6393–6542 of `video-msNEBxJE5PPDqenBM`. The thermal benchmark uses frames 745–894 of `video-4FRnNpmSmwktFJKjg`. Compare backends within each row. Scene content and class counts differ. Full validation on Jetson is pending.

[Kernel verification](benchmarks/cuda_kernel_check_gtx1650.json) compares masks from identical RGB TensorRT FP32 outputs. Agreement between backends measures consistency. Accuracy requires annotated masks. The [thermal evaluation](training/yolo_thermal.metrics.json) measured 47.96% mask mAP50 on 14 annotated frames from one video, a limited test set.

On [80 thermal frames from eight independent videos](benchmarks/thermal_detection_gtx1650.json), fine-tuning raised detection F1 from 33.33% to 45.94%. Recall rose from 20.41% to 34.53%, while precision fell from 90.86% to 68.62%. These are box metrics for the five shared classes at confidence 0.25 and matching IoU 0.50. Use `--reference models/yolo26/segment/yolo26n-seg.pt` with [evaluate.py](training/evaluate.py) to compare against the original COCO model.

Run `python -m unittest discover -s tests -v` for synthetic checks of class boundaries, overlapping detections, empty masks and frame selection. CUDA checks run when a compatible GPU is available.
