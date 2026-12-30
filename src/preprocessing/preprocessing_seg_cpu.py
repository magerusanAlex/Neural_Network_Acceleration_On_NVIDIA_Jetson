from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[2]

IMAGE_PATH = (
    ROOT
    / "data/raw/flir_adas_v2/images_rgb_val/data"
    / "video-Chrih8BX8fbZLmsoX-frame-001292-DxauLXa3S44rh37Z7.jpg"
)

OUTPUT_DIR = ROOT / "results/yolo26/segment/preprocessing/inputs"
IMAGE_SIZE = 640


def preprocess_cpu(image):
    height, width = image.shape[:2]

    scale = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    new_width = max(round(width * scale), 1)
    new_height = max(round(height * scale), 1)

    resized = image
    if (width, height) != (new_width, new_height):
        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR,
        )

    pad_x = (IMAGE_SIZE - new_width) / 2
    pad_y = (IMAGE_SIZE - new_height) / 2

    left = round(pad_x - 0.1)
    right = round(pad_x + 0.1)
    top = round(pad_y - 0.1)
    bottom = round(pad_y + 0.1)

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None]
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)
    tensor /= np.float32(255.0)

    geometry = {
        "original_shape": (height, width),
        "resized_shape": (new_height, new_width),
        "scale": scale,
        "padding": (left, top, right, bottom),
    }

    return tensor, padded, geometry


def main():
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(f"Nu putem citi imaginea: {IMAGE_PATH}")

    tensor, padded, geometry = preprocess_cpu(image)

    reference_image = LetterBox(
        new_shape=(IMAGE_SIZE, IMAGE_SIZE),
        auto=False,
        scale_fill=False,
        scaleup=True,
        center=True,
    )(image=image.copy())

    reference = torch.from_numpy(reference_image).unsqueeze(0)
    reference = reference.permute(0, 3, 1, 2).contiguous()
    reference = reference.flip(1).float().div_(255).numpy()

    difference = np.abs(tensor - reference)

    print(f"Imagine originală: {image.shape}")
    print(f"Tensor: {tensor.shape}, tip: {tensor.dtype}")
    print(f"Interval valori: [{tensor.min():.6f}, {tensor.max():.6f}]")
    print(f"Geometrie: {geometry}")
    print(f"Diferență maximă față de referință: {difference.max():.9f}")

    np.testing.assert_allclose(tensor, reference, rtol=0, atol=1e-7)
    print("Verificare preprocesare CPU: OK")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "letterbox_cpu.png"
    if not cv2.imwrite(str(output_path), padded):
        raise RuntimeError(f"Nu putem salva: {output_path}")

    print(f"Imagine salvată: {output_path}")


if __name__ == "__main__":
    main()