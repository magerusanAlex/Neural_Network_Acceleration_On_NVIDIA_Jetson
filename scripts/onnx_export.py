"""Export static raw YOLO26 predictions. NMS runs in the application."""
import argparse
import sys
from pathlib import Path

import onnx
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/inference"))
from model_config import MODELS, RGB


def main(spec=RGB):
    if not spec.weights.is_file():
        raise FileNotFoundError(spec.weights)
    model = YOLO(str(spec.weights))
    if model.task != spec.task or model.names != spec.names():
        raise ValueError(f"Unexpected task or class order in {spec.weights.name}")

    path = Path(model.export(format="onnx", imgsz=640, batch=1, dynamic=False,
                             nms=None, device="cpu"))
    if path.resolve() != spec.onnx.resolve():
        raise RuntimeError(f"Unexpected export path: {path}")

    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    outputs = {t.name: tuple(d.dim_value for d in t.type.tensor_type.shape.dim)
               for t in graph.graph.output}
    expected = spec.output_shapes
    if outputs != expected:
        raise ValueError(f"Expected raw outputs {expected}, got {outputs}")
    print(f"Verified {path.name}: {outputs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="rgb")
    main(MODELS[parser.parse_args().model])
