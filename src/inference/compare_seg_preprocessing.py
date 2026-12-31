from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import tensorrt as trt

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src/preprocessing"))
sys.path.insert(0, str(ROOT / "src/postprocessing"))

from preprocessing_seg_cpu import IMAGE_PATH, preprocess_cpu
from preprocessing_seg_gpu import preprocess_gpu
from postprocessing_seg import postprocess_seg

from seg_pipeline import ENGINE_DIR
from mask_metrics import compare_instances

ENGINE_PATH = ENGINE_DIR / "yolo26n-seg_fp32.engine"


def run_engine(engine, context, tensor, return_cpu=True):
    """Rulează motorul FP32; opțional păstrează ieșirile pe GPU."""
    if tensor.device != torch.device("cuda:0"):
        raise ValueError("Intrarea trebuie să fie pe cuda:0.")

    if tensor.dtype != torch.float32 or not tensor.is_contiguous():
        raise ValueError("Intrarea trebuie să fie float32 și contiguă.")

    outputs = {}
    input_count = 0

    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        shape = tuple(engine.get_tensor_shape(name))

        if any(dimension <= 0 for dimension in shape):
            raise RuntimeError("Acest script presupune un motor static.")

        if engine.get_tensor_dtype(name) != trt.float32:
            raise RuntimeError(f"{name}: ne așteptam la un tensor FP32.")

        if engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
            raise RuntimeError(f"{name}: ne așteptam la memorie GPU.")

        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_count += 1

            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"Forma intrării: {tuple(tensor.shape)}, "
                    f"forma cerută: {shape}"
                )

            buffer = tensor
        else:
            buffer = torch.empty(
                shape,
                dtype=torch.float32,
                device="cuda:0",
            )
            outputs[name] = buffer

        if not context.set_tensor_address(name, buffer.data_ptr()):
            raise RuntimeError(f"Nu putem lega tensorul: {name}")

    if input_count != 1:
        raise RuntimeError("Ne așteptam la o singură intrare.")

    # Același stream ca operațiile PyTorch care pregătesc intrarea.
    stream = torch.cuda.current_stream(device=0)

    if not context.execute_async_v3(stream_handle=stream.cuda_stream):
        raise RuntimeError("Inferența TensorRT a eșuat.")

    stream.synchronize()

    if not return_cpu:
        return outputs

    return {
        name: output.cpu().numpy()
        for name, output in outputs.items()
    }


def print_difference(label, reference, candidate):
    if not np.isfinite(reference).all():
        raise RuntimeError(f"{label}: referința conține NaN/Inf.")

    if not np.isfinite(candidate).all():
        raise RuntimeError(f"{label}: rezultatul conține NaN/Inf.")

    difference = np.abs(reference - candidate)

    print(f"\n{label}")
    print(f"  Formă: {reference.shape}")
    print(f"  Diferență maximă: {difference.max():.9f}")
    print(f"  Diferență medie: {difference.mean():.9f}")


def save_mask_comparison(
    image, cpu_boxes, cpu_masks, gpu_boxes, gpu_masks,
    output_dir=None,
):
    if output_dir is None:
        output_dir = (
            ROOT / "results/yolo26/segment/preprocessing/image_fp32"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Imaginea cu margini, în același spațiu ca măștile.
    _, background, _ = preprocess_cpu(image)

    colors = {0: (0, 200, 0), 2: (255, 150, 0)}  # COCO person and car, BGR

    def draw_masks(boxes, masks):
        canvas = background.copy()

        for box, mask in zip(boxes, masks):
            color = colors.get(int(box[5]), (0, 200, 255))
            color_array = np.asarray(color, dtype=np.float32)

            canvas[mask] = np.rint(
                0.55 * canvas[mask].astype(np.float32)
                + 0.45 * color_array
            ).astype(np.uint8)

            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            cv2.drawContours(
                canvas,
                contours,
                contourIdx=-1,
                color=color,
                thickness=1,
            )

        return canvas

    cpu_overlay = draw_masks(cpu_boxes, cpu_masks)
    gpu_overlay = draw_masks(gpu_boxes, gpu_masks)

    # Reuniunea măștilor: pixelii segmentați de cel puțin un obiect.
    cpu_union = np.any(cpu_masks, axis=0)
    gpu_union = np.any(gpu_masks, axis=0)

    common = cpu_union & gpu_union
    only_cpu = cpu_union & ~gpu_union
    only_gpu = gpu_union & ~cpu_union

    difference_image = (background.astype(np.float32) * 0.35).astype(
        np.uint8
    )

    difference_image[common] = (180, 180, 180)
    difference_image[only_cpu] = (0, 0, 255)   # roșu
    difference_image[only_gpu] = (255, 255, 0) # cyan

    images = {
        "masks_cpu.png": cpu_overlay,
        "masks_gpu.png": gpu_overlay,
        "masks_difference.png": difference_image,
    }

    for filename, rendered_image in images.items():
        path = output_dir / filename

        if not cv2.imwrite(str(path), rendered_image):
            raise RuntimeError(f"Nu putem salva: {path}")

        print(f"Imagine salvată: {path}")

    print("\nLegenda imaginii diferențelor:")
    print("  Gri: suprafață segmentată de ambele variante")
    print("  Roșu: suprafață segmentată doar în varianta CPU")
    print("  Cyan: suprafață segmentată doar în varianta GPU")
    print(f"Pixeli doar CPU: {np.count_nonzero(only_cpu)}")
    print(f"Pixeli doar GPU: {np.count_nonzero(only_gpu)}")

@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nu este disponibilă.")

    torch.cuda.set_device(0)

    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(ENGINE_PATH)

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    # Varianta A: preprocesare CPU, apoi transfer pe GPU.
    cpu_array, _, cpu_geometry = preprocess_cpu(image)
    cpu_input = torch.from_numpy(cpu_array).to("cuda:0")

    # Varianta B: preprocesare GPU, tensorul rămâne pe GPU.
    gpu_input, gpu_geometry = preprocess_gpu(image)

    if cpu_geometry != gpu_geometry:
        raise RuntimeError("Geometria celor două intrări diferă.")

    logger = trt.Logger(trt.Logger.WARNING)

    # Păstrăm runtime-ul în viață cât timp folosim motorul.
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(ENGINE_PATH.read_bytes())

    if engine is None:
        raise RuntimeError("Nu putem încărca motorul TensorRT.")

    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Nu putem crea contextul TensorRT.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"TensorRT: {trt.__version__}")
    print(f"Motor: {ENGINE_PATH.name}")

    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        print(
            f"{name}: {tuple(engine.get_tensor_shape(name))}, "
            f"{engine.get_tensor_dtype(name)}"
        )

    cpu_outputs = run_engine(engine, context, cpu_input)
    gpu_outputs = run_engine(engine, context, gpu_input)

    for name, reference in cpu_outputs.items():
        candidate = gpu_outputs[name]

        print_difference(
            f"{name} — ieșire completă",
            reference,
            candidate,
        )

        if name == "output0":
            mask_start = reference.shape[1] - 32
            for label, start, end in (
                ("Coordonate chenare", 0, 4),
                ("Scoruri clase", 4, mask_start),
                ("Coeficienți măști", mask_start, reference.shape[1]),
            ):
                print_difference(
                    label,
                    reference[:, start:end, :],
                    candidate[:, start:end, :],
                )

    cpu_boxes, cpu_masks = postprocess_seg(
        cpu_outputs, image.shape[:2]
    )
    gpu_boxes, gpu_masks = postprocess_seg(
        gpu_outputs, image.shape[:2]
    )

    compare_instances(
        cpu_boxes, cpu_masks,
        gpu_boxes, gpu_masks,
    )

    save_mask_comparison(
        image,
        cpu_boxes,
        cpu_masks,
        gpu_boxes,
        gpu_masks,
    )


if __name__ == "__main__":
    main()