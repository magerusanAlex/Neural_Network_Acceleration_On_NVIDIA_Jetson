"""Verificare read-only înainte de construirea motoarelor pe Jetson."""
from pathlib import Path
import ctypes.util
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
errors = []
print("Platforma:", platform.platform(), platform.machine())
print("Python:", sys.version.split()[0])
release = Path("/etc/nv_tegra_release")
if release.exists():
    print("L4T:", release.read_text().strip())
else:
    print("L4T: absent (acest sistem nu este confirmat drept Jetson)")
for name in ("torch", "torchvision", "tensorrt", "cv2", "numpy", "ultralytics", "psutil"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "OK"))
        if name == "torch":
            if not module.cuda.is_available():
                errors.append("CUDA nu este disponibila in PyTorch")
            else:
                print("GPU:", module.cuda.get_device_name(0), "CUDA:", module.version.cuda)
        if name == "tensorrt" and int(module.__version__.split('.')[0]) != 10:
            errors.append("Codul este verificat cu TensorRT 10.x; versiunea instalata necesita adaptare")
    except Exception as error:
        errors.append(f"{name}: {error}")
nvrtc = ctypes.util.find_library("nvrtc")
print("NVRTC sistem:", nvrtc or "negasit; se verifica biblioteca din mediul PyTorch la rulare")
for relative in (
    "models/yolo26/segment/yolo26n-seg.onnx",
    "data/raw/flir_adas_v2/images_rgb_val/data/video-Chrih8BX8fbZLmsoX-frame-001292-DxauLXa3S44rh37Z7.jpg",
):
    if not (ROOT / relative).is_file():
        errors.append(f"Fisier lipsa: {relative}")
folder = ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"
frames = list(folder.glob("video-RMxN6a4CcCeLGu4tA-frame-*.jpg"))
print("Cadre disponibile:", len(frames))
if len(frames) < 150:
    errors.append("Pentru benchmark sunt necesare cel putin 150 de cadre ale secventei")
if errors:
    print("\nDE REZOLVAT:")
    print("\n".join(errors))
    sys.exit(1)
print("\nVerificari de baza OK. Urmeaza construirea motoarelor si testul aplicatiei.")
