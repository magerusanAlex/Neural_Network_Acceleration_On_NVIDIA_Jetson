"""Shared inference setup for the interactive demo and the benchmark."""
import time

import cv2
import torch

from seg_pipeline import PREPROCESSING, POSTPROCESSING, SegmentationPipeline


def artifacts_for(spec, with_pytorch):
    paths = {p: spec.engine(p) for p in ("fp32", "fp16")}
    if with_pytorch:
        paths["pytorch"] = spec.weights
    return paths


class PyTorchReference:
    def __init__(self, spec):
        from ultralytics import YOLO

        self.path = spec.weights
        self.model = YOLO(str(self.path), task="segment")
        if self.model.names != spec.names():
            raise ValueError(f"{self.path.name}: unexpected class order")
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


def decode(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Nu pot citi {path}")
    return image


def pipeline_for(key, spec):
    if key == "pytorch":
        return PyTorchReference(spec)
    return SegmentationPipeline(key, PREPROCESSING, POSTPROCESSING, spec)


def warmup(pipeline, images, count, key):
    for i in range(count):
        pipeline.run(images[i % len(images)])
    if key == "pytorch":
        model = pipeline.model.predictor.model
        if model.end2end or model.fp16:
            raise RuntimeError("Referința PyTorch trebuie să fie FP32 cu NMS.")
