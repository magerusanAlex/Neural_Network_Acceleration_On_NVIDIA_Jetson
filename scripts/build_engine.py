"""Build a static TensorRT engine on the target GPU."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import tensorrt as trt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/inference"))
from model_config import MODELS, RGB

WORKSPACE_BYTES = 1 << 30


def build(spec, precision, logger):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(spec.onnx)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parsing failed:\n" + "\n".join(errors))
    if network.num_inputs != 1 or tuple(network.get_input(0).shape) != (1, 3, 640, 640):
        raise ValueError("Expected a single static 1x3x640x640 input")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    config.clear_flag(trt.BuilderFlag.INT8)
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.FP16)

    start = time.perf_counter()
    data = builder.build_serialized_network(network, config)
    elapsed = time.perf_counter() - start
    if data is None:
        raise RuntimeError("TensorRT engine build failed")
    return bytes(data), elapsed


def main(precision="fp32", spec=RGB):
    if precision not in ("fp32", "fp16"):
        raise ValueError(precision)
    if not spec.onnx.is_file():
        raise FileNotFoundError(spec.onnx)
    logger = trt.Logger(trt.Logger.WARNING)
    data, elapsed = build(spec, precision, logger)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(data)
    if engine is None:
        raise RuntimeError("TensorRT could not load the new engine")

    metadata = {
        "task": spec.task, "precision_enabled": precision, "tf32_enabled": False,
        "tensorrt": trt.__version__, "platform": platform.platform(),
        "architecture": platform.machine(),
        "onnx_sha256": hashlib.sha256(spec.onnx.read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256(data).hexdigest(),
        "build_seconds": elapsed, "workspace_bytes": WORKSPACE_BYTES,
        "io": [
            {"name": name, "shape": list(engine.get_tensor_shape(name)),
             "dtype": str(engine.get_tensor_dtype(name)),
             "mode": str(engine.get_tensor_mode(name))}
            for name in engine
        ],
    }
    path = spec.engine(precision)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.with_suffix(".build.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified {path.name} ({len(data) / 2**20:.2f} MiB, {elapsed:.2f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="rgb")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()
    main(args.precision, MODELS[args.model])
