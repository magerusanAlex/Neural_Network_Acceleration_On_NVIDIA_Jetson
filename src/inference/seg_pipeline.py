"""Aplicație YOLO26n-seg: preprocesare CUDA -> TensorRT -> postprocesare CUDA."""
import argparse
from pathlib import Path
import json
import sys
import time
from functools import partial

import cv2
import torch
import tensorrt as trt

from model_config import RGB, SEGMENTATION, ROOT

ENGINE_DIR = RGB.engine_dir
RESULTS_DIR = RGB.results
sys.path.insert(0, str(ROOT / "src/preprocessing"))
sys.path.insert(0, str(ROOT / "src/postprocessing"))
from preprocessing_seg_cpu import IMAGE_PATH
from preprocessing_seg_gpu import preprocess_gpu
from postprocessing_seg import postprocess_seg_gpu

PRECISION = "fp32"
POSTPROCESSING = "fused"
PREPROCESSING = "fused"  # "torch" păstrează implementarea inițială


class SegmentationPipeline:
    """Un motor, un stream și buffere de ieșire reutilizate între cadre."""
    def __init__(self, precision, preprocessing="torch", postprocessing="torch", spec=RGB):
        if precision not in {"fp32", "fp16"}:
            raise ValueError("Precizia trebuie să fie fp32 sau fp16.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA nu este disponibilă.")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        if preprocessing not in {"torch", "fused"}:
            raise ValueError("Preprocesarea trebuie să fie torch sau fused.")
        self.preprocess = preprocess_gpu
        if preprocessing == "fused":
            from preprocessing_seg_fused import preprocess_fused
            self.preprocess = preprocess_fused
        if postprocessing not in {"torch", "fused"}:
            raise ValueError("Postprocesare necunoscuta.")
        self.postprocess = partial(postprocess_seg_gpu, implementation=postprocessing)
        self.postprocessing = postprocessing
        self.preprocessing = preprocessing
        self.precision = precision
        self.path = spec.engine(precision)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Nu putem încărca {self.path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Nu putem crea contextul TensorRT.")
        self.stream = torch.cuda.Stream(device=0)
        self.stream.wait_stream(torch.cuda.current_stream(device=0))
        self._bind_buffers(spec.output_shapes)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        self.stream.synchronize()

    def _bind_buffers(self, expected):
        """Allocate once and verify the model layout before processing any frames."""
        self.outputs = {}
        self.input_name = None
        inputs = 0
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            # Ambele motoare existente expun I/O FP32, inclusiv cel FP16.
            if self.engine.get_tensor_dtype(name) != trt.float32:
                raise ValueError(f"I/O non-FP32 nesuportat: {name}")
            if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                raise ValueError(f"I/O în afara GPU: {name}")
            if any(d <= 0 for d in shape):
                raise ValueError("Aplicația necesită motor cu forme statice.")
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs += 1
                if shape != (1, 3, 640, 640):
                    raise ValueError(f"Intrare neașteptată: {shape}")
                self.input_name = name
            else:
                with torch.cuda.stream(self.stream):
                    output = torch.empty(shape, dtype=torch.float32, device="cuda:0")
                self.outputs[name] = output
                if not self.context.set_tensor_address(name, output.data_ptr()):
                    raise RuntimeError(f"Nu putem lega {name}")
        if inputs != 1:
            raise ValueError("Este necesară exact o intrare.")
        if {k: tuple(t.shape) for k, t in self.outputs.items()} != expected:
            raise ValueError(f"{self.path.name}: expected {expected}")

    @torch.inference_mode()
    def run(self, image):
        """Întoarce rezultate CUDA; latența include H2D, fără decodare/desenare/D2H."""
        start = time.perf_counter()
        with torch.cuda.stream(self.stream):
            self.events[0].record()
            tensor, geometry = self.preprocess(image)
            self.events[1].record()
            if not self.context.set_tensor_address(self.input_name, tensor.data_ptr()):
                raise RuntimeError("Nu putem lega intrarea.")
            if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                raise RuntimeError("Inferența a eșuat.")
            self.events[2].record()
            boxes, masks = self.postprocess(self.outputs, image.shape[:2])
            self.events[3].record()
        self.stream.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        timing = {
            "pipeline_wall_ms": wall_ms,
            "preprocess_stream_ms": self.events[0].elapsed_time(self.events[1]),
            "inference_stream_ms": self.events[1].elapsed_time(self.events[2]),
            "postprocess_stream_ms": self.events[2].elapsed_time(self.events[3]),
        }
        return boxes, masks, geometry, timing


def main(output_dir=None, spec=RGB, precision=PRECISION, image_path=None):
    from ultralytics.engine.results import Results

    if image_path is None:
        image_path = IMAGE_PATH if spec == RGB else min(spec.frames.glob(f"{spec.sequence}-*.jpg"), default=None)
        if image_path is None:
            raise FileNotFoundError(spec.frames)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    pipeline = SegmentationPipeline(precision, PREPROCESSING, POSTPROCESSING, spec)
    for _ in range(20):
        pipeline.run(image)
    boxes, masks, _, timing = pipeline.run(image)
    result = Results(image, path=str(image_path), names=spec.names(),
                     boxes=boxes.cpu(), masks=masks.cpu())
    if output_dir is None:
        output_dir = spec.results / "pipeline" / f"{precision}_pre_{PREPROCESSING}_post_{POSTPROCESSING}"
    folder = output_dir.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    output_image = folder / "image.jpg"
    encoded, buffer = cv2.imencode(".jpg", result.plot())
    if not encoded:
        raise RuntimeError(f"OpenCV nu a putut codifica imaginea JPEG pentru {output_image}.")
    output_image.write_bytes(buffer.tobytes())
    report = {
        "engine": pipeline.path.relative_to(ROOT).as_posix(),
        "precision": precision, "preprocessing": PREPROCESSING, "postprocessing": POSTPROCESSING,
        "timing_single_frame": timing, "boxes_xyxy_score_class": boxes.cpu().tolist(),
    }
    (folder / "image.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Motor: {pipeline.path.name}; detecții: {len(boxes)}")
    print(f"Imagine: {output_image}")
    print("Pentru comparația kernelului folosește benchmark_seg_cuda_preprocessing.py.")
    print("benchmark_seg_pipeline.py compara FP32/FP16 cu ambele kerneluri proprii activate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ruleaza segmentarea pe fotografia de test.")
    parser.add_argument("--output-dir", type=Path, help="Director pentru image.jpg si image.json.")
    parser.add_argument("--model", choices=SEGMENTATION, default="rgb")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default=PRECISION)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    main(args.output_dir, SEGMENTATION[args.model], args.precision, args.image)
