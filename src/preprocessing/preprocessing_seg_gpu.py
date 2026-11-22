import cv2
import numpy as np
import torch
import torch.nn.functional as F

from preprocessing_seg_cpu import (
    IMAGE_PATH,
    IMAGE_SIZE,
    OUTPUT_DIR,
    preprocess_cpu,
)


@torch.inference_mode()
def preprocess_gpu(image):
    height, width = image.shape[:2]

    scale = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    new_width = max(round(width * scale), 1)
    new_height = max(round(height * scale), 1)

    pad_x = (IMAGE_SIZE - new_width) / 2
    pad_y = (IMAGE_SIZE - new_height) / 2

    left = round(pad_x - 0.1)
    right = round(pad_x + 0.1)
    top = round(pad_y - 0.1)
    bottom = round(pad_y + 0.1)

    # Transferăm imaginea uint8 pe GPU.
    tensor = torch.from_numpy(
        np.ascontiguousarray(image)
    ).to("cuda:0")

    # HWC -> NCHW și conversie în float32.
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.contiguous().float()

    if (width, height) != (new_width, new_height):
        tensor = F.interpolate(
            tensor,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )

        # Referința OpenCV redimensionează o imagine uint8.
        # Reproducem cuantizarea la valori întregi 0–255.
        tensor = tensor.round().clamp_(0, 255)

    # Ordinea cerută de F.pad: stânga, dreapta, sus, jos.
    tensor = F.pad(
        tensor,
        (left, right, top, bottom),
        mode="constant",
        value=114,
    )

    # BGR -> RGB, apoi normalizare.
    tensor = tensor.flip(1).div_(255.0).contiguous()

    geometry = {
        "original_shape": (height, width),
        "resized_shape": (new_height, new_width),
        "scale": scale,
        "padding": (left, top, right, bottom),
    }

    return tensor, geometry


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nu este disponibilă. Rulează din mediul .venv "
            "în care ai folosit PyTorch pe GTX 1650."
        )

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(f"Nu putem citi: {IMAGE_PATH}")

    cpu_tensor, _, cpu_geometry = preprocess_cpu(image)
    gpu_tensor, gpu_geometry = preprocess_gpu(image)

    # Copiem înapoi doar pentru comparație și salvarea imaginii.
    # La integrarea TensorRT, intrarea va rămâne pe GPU.
    gpu_array = gpu_tensor.cpu().numpy()

    if gpu_array.shape != cpu_tensor.shape:
        raise RuntimeError("Formele CPU și GPU diferă.")

    if gpu_geometry != cpu_geometry:
        raise RuntimeError("Geometria CPU și GPU diferă.")

    if not np.isfinite(gpu_array).all():
        raise RuntimeError("Tensorul GPU conține valori nevalide.")

    difference = np.abs(cpu_tensor - gpu_array)
    max_difference = float(difference.max())
    mean_difference = float(difference.mean())

    # Numărăm componentele de culoare, nu pixelii întregi.
    changed_percent = float(
        np.mean(difference > 1e-7) * 100
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dispozitiv tensor: {gpu_tensor.device}")
    print(f"Tensor: {tuple(gpu_tensor.shape)}, tip: {gpu_tensor.dtype}")
    print(f"Geometrie: {gpu_geometry}")
    print(f"Diferență maximă: {max_difference:.9f}")
    print(f"Diferență medie: {mean_difference:.9f}")
    print(f"Diferență maximă pe scara 0–255: {max_difference * 255:.4f}")
    print(f"Componente diferite: {changed_percent:.2f}%")

    # Prag de diagnostic, nu validare a calității segmentării.
    if max_difference <= 1.0 / 255.0 + 1e-6:
        print("Comparație numerică: diferențe de cel mult 1/255.")
    else:
        print("Comparație numerică: diferențe peste 1/255; de investigat.")

    rgb = gpu_array[0].transpose(1, 2, 0)
    rgb = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "letterbox_gpu.png"

    if not cv2.imwrite(str(output_path), bgr):
        raise RuntimeError(f"Nu putem salva: {output_path}")

    print(f"Imagine salvată: {output_path}")


if __name__ == "__main__":
    main()