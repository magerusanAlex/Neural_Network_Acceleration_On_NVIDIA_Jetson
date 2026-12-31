"""Verifica intrarile, bibliotecile si kernelurile inaintea construirii motoarelor."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in ("inference", "preprocessing", "postprocessing"):
    sys.path.insert(0, str(ROOT / "src" / folder))

from model_config import RGB, SEGMENTATION


def check_inputs(paths, spec):
    import cv2
    import numpy as np

    onnx, weights = spec.onnx, spec.weights
    filename = "pc_gtx1650.json" if spec == RGB else "thermal_gtx1650.json"
    reference = ROOT / "benchmarks" / filename
    identity = {"onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
                "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    manifest = None
    if reference.is_file():
        report = json.loads(reference.read_text(encoding="utf-8"))
        manifest = report["frame_manifest"]
        if len(manifest) != len(paths):
            raise ValueError(f"{len(paths)} cadre, dar {reference} contine {len(manifest)}.")
        for key, path in (("onnx_sha256", onnx), ("weights_sha256", weights)):
            if identity[key] != report["model_identity"].get(key):
                raise ValueError(f"SHA-256 diferit fata de {reference}: {path}")
    else:
        print(f"Atentie: lipseste {reference}. Comparatia cu datele PC este omisa.")

    for index, path in enumerate(paths):
        data = path.read_bytes()
        if manifest is not None:
            expected = manifest[index]
            if path.name != expected["file"]:
                raise ValueError(f"Cadru {index}: {path.name}, asteptat {expected['file']}.")
            if hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"SHA-256 diferit fata de {reference}: {path}")
        if not data or cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            raise RuntimeError(f"OpenCV nu poate decoda {path}")
    print(f"{len(paths)} cadre decodate.")
    if manifest is not None:
        print("Modele si cadre identice cu referinta PC.")
    return identity["onnx_sha256"]


def check_engines(spec, onnx_sha256):
    for precision in ("fp32", "fp16"):
        engine = spec.engine(precision)
        build = engine.with_suffix(".build.json")
        option = "" if spec == RGB else " --model thermal"
        command = f"python3 scripts/build_engine.py{option} --precision {precision}"
        if not engine.is_file():
            print(f"Lipseste {engine.name}. Ruleaza {command}")
            continue
        if not engine.stat().st_size:
            raise ValueError(f"Motor gol: {engine}. Ruleaza {command}")
        if not build.is_file():
            print(f"Atentie: lipseste {build}. Originea motorului nu poate fi verificata.")
            continue
        metadata = json.loads(build.read_text(encoding="utf-8"))
        expected = {"precision_enabled": precision, "tf32_enabled": False,
                    "onnx_sha256": onnx_sha256,
                    "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest()}
        # Metadatele mai vechi nu salveaza TF32 si amprenta motorului.
        for key, value in expected.items():
            if key not in metadata and key in ("tf32_enabled", "engine_sha256"):
                print(f"Atentie: {build.name} nu contine {key}, verificarea este omisa.")
                continue
            if metadata.get(key) != value:
                raise ValueError(f"{build}: {key} nu corespunde. Ruleaza {command}")
        print(f"{engine.name}: metadatele disponibile corespund.")


def main(spec=RGB):
    print(f"Platforma: {platform.platform()} ({platform.machine()})")
    print(f"Python: {sys.version.split()[0]}")
    release = Path("/etc/nv_tegra_release")
    if release.is_file():
        print(f"L4T: {release.read_text().splitlines()[0]}")

    import cv2
    import numpy as np
    import tensorrt as trt
    import torch
    print(f"NumPy {np.__version__}, PyTorch {torch.__version__}")
    try:
        sample = np.arange(4, dtype=np.float32)
        if not np.array_equal(torch.from_numpy(sample).numpy(), sample):
            raise ValueError("Valori diferite dupa conversie.")
    except Exception as error:
        raise RuntimeError(f"Conversia NumPy -> PyTorch -> NumPy a esuat: {error}") from error

    import torchvision
    from torchvision.ops import nms

    from flir_frames import get_frames
    from postprocessing_seg_fused import resize_threshold_crop
    from preprocessing_seg_cpu import IMAGE_PATH
    from preprocessing_seg_fused import preprocess_fused

    paths = get_frames(spec.frames, spec.sequence)
    image_path = IMAGE_PATH if spec == RGB else paths[0]
    for path in (spec.onnx, spec.weights, image_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    print(f"Secventa: {spec.sequence}, {len(paths)} cadre")
    print(f"Primul: {paths[0].name}")
    print(f"Ultimul: {paths[-1].name}")
    onnx_sha256 = check_inputs(paths, spec)
    print(f"Directorul motoarelor: {spec.engine_dir}")
    check_engines(spec, onnx_sha256)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nu este disponibila in PyTorch.")

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"OpenCV nu poate deschide {image_path}")
    with torch.inference_mode():
        tensor, _ = preprocess_fused(image)
        if tuple(tensor.shape) != (1, 3, 640, 640) or not tensor.is_cuda:
            raise RuntimeError("Preprocesarea CUDA a intors un tensor neasteptat.")

        boxes = torch.tensor([[0.0, 0.0, 640.0, 640.0]], device=tensor.device)
        scores = torch.ones(1, device=tensor.device)
        if nms(boxes, scores, 0.7).tolist() != [0]:
            raise RuntimeError("Testul NMS CUDA a esuat.")

        logits = torch.ones((1, 160, 160), device=tensor.device)
        mask = resize_threshold_crop(logits, boxes)
        if mask.shape != (1, 640, 640) or not mask.all().item():
            raise RuntimeError("Testul kernelului CUDA pentru masti a esuat.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, TensorRT {trt.__version__}")
    print("Date, CUDA, NMS si ambele kerneluri: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SEGMENTATION, default="rgb")
    try:
        main(SEGMENTATION[parser.parse_args().model])
    except Exception as error:
        sys.exit(f"Verificare Jetson esuata: {type(error).__name__}: {error}")
