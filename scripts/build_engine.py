from pathlib import Path
import time
import argparse
import os
import hashlib
import json
import platform

import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]

# Alegem "detect" pentru YOLO26n sau "segment" pentru YOLO26n-seg.
TASK = "segment"
MODEL_NAME = "yolo26n" if TASK == "detect" else "yolo26n-seg"
MODEL_DIR = ROOT / "models/yolo26" / TASK


ONNX_PATH = MODEL_DIR / f"{MODEL_NAME}.onnx"

PRECISION = "fp32"
ENGINE_DIR = MODEL_DIR
if os.name != "nt":
    ENGINE_DIR = MODEL_DIR / ("wsl" if os.environ.get("WSL_DISTRO_NAME") else "linux")
ENGINE_PATH = ENGINE_DIR / f"{MODEL_NAME}_{PRECISION}.engine"

WORKSPACE_BYTES = 1024*1024*1024

def main(precision=PRECISION):
    engine_path = ENGINE_DIR / f"{MODEL_NAME}_{precision}.engine"

    if precision not in {"fp32", "fp16"}:
        raise ValueError("precision trebuie să fie 'fp32' sau 'fp16'.")

    if not ONNX_PATH.is_file():
        raise FileNotFoundError(ONNX_PATH)

    print(f"TensorRT ver. = {trt.__version__}")

    logger = trt.Logger(trt.Logger.INFO)

    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(ONNX_PATH)):
        for index in range(parser.num_errors):
            print(parser.get_error(index))

        raise RuntimeError("TensorRT nu a putut interpreta modelul ONNX.")

    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        print(
            f"Intrare: {tensor.name}, "
            f"formă={tuple(tensor.shape)}, tip={tensor.dtype}"
        )

    for index in range(network.num_outputs):
        tensor = network.get_output(index)
        print(
            f"Ieșire: {tensor.name}, "
            f"formă={tuple(tensor.shape)}, tip={tensor.dtype}"
        )

    if network.num_inputs != 1:
        raise RuntimeError("eroare")

    input_shape = tuple(network.get_input(0).shape)

    if input_shape != (1, 3, 640, 640):
        raise RuntimeError(f"{input_shape}")

    config = builder.create_builder_config()

    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        WORKSPACE_BYTES,
    )

    #config.clear_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.INT8)
    config.clear_flag(trt.BuilderFlag.TF32)

    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.FP16)

    start = time.perf_counter()

    serialized_engine = builder.build_serialized_network(
        network,
        config,
    )

    elapsed = time.perf_counter() - start

    if serialized_engine is None:
        raise RuntimeError(
            "Construirea motorului a eșuat. Verifică mesajele TensorRT."
        )

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)

    if engine is None:
        raise RuntimeError("Motorul construit nu a putut fi încărcat.")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized_engine))
    metadata = {
        "task": TASK,
        "precision_enabled": precision,
        "tf32_enabled": False,
        "tensorrt": trt.__version__,
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "onnx_sha256": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        "build_seconds": elapsed,
        "workspace_bytes": WORKSPACE_BYTES,
        "io": [
            {"name": engine.get_tensor_name(i),
             "shape": list(engine.get_tensor_shape(engine.get_tensor_name(i))),
             "dtype": str(engine.get_tensor_dtype(engine.get_tensor_name(i))),
             "mode": str(engine.get_tensor_mode(engine.get_tensor_name(i)))}
            for i in range(engine.num_io_tensors)
        ],
    }
    engine_path.with_suffix(".build.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nMotor salvat: {engine_path}")
    print(f"Dimensiune: {engine_path.stat().st_size / (1024 ** 2):.2f} MiB")
    print(f"Timp de construire: {elapsed:.2f} secunde")
    print("Verificare încărcare motor: OK")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construieste motorul pe dispozitivul curent.")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default=PRECISION)
    main(parser.parse_args().precision)
