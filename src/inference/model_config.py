"""Paths and output layout for the supported static YOLO26 models."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLATFORM_TAG = "windows" if os.name == "nt" else ("wsl" if os.getenv("WSL_DISTRO_NAME") else "linux")
THERMAL_NAMES = ("bicycle", "car", "motorcycle", "person", "traffic light")


@dataclass(frozen=True)
class Model:
    folder: str
    stem: str
    task: str = "segment"

    @property
    def directory(self):
        return ROOT / "models/yolo26" / self.folder

    @property
    def weights(self):
        return self.directory / f"{self.stem}.pt"

    @property
    def onnx(self):
        return self.directory / f"{self.stem}.onnx"

    @property
    def engine_dir(self):
        return self.directory if PLATFORM_TAG == "windows" else self.directory / PLATFORM_TAG

    def engine(self, precision):
        return self.engine_dir / f"{self.stem}_{precision}.engine"

    def backend_paths(self):
        return {"pytorch": self.weights, "onnx": self.onnx,
                "tensorrt_fp32": self.engine("fp32"), "tensorrt_fp16": self.engine("fp16")}

    @property
    def num_classes(self):
        return len(THERMAL_NAMES) if self.folder == "thermal" else 80

    @property
    def output_shapes(self):
        channels = 4 + self.num_classes
        if self.task == "detect":
            return {"output0": (1, channels, 8400)}
        return {"output0": (1, channels + 32, 8400), "output1": (1, 32, 160, 160)}

    @property
    def results(self):
        path = ROOT / "results/yolo26" / self.folder
        return path if PLATFORM_TAG == "windows" else path / PLATFORM_TAG

    @property
    def frames(self):
        if self.folder == "thermal":
            return ROOT / "data/raw/flir_adas_v2/video_thermal_test/data"
        packed = ROOT / "data/video"
        return packed if packed.is_dir() else ROOT / "data/raw/flir_adas_v2/video_rgb_test/data"

    @property
    def sequence(self):
        return "video-4FRnNpmSmwktFJKjg" if self.folder == "thermal" else "video-msNEBxJE5PPDqenBM"

    def names(self):
        if self.folder == "thermal":
            return dict(enumerate(THERMAL_NAMES))
        from ultralytics.utils import YAML, ROOT as ultra_root
        return YAML.load(ultra_root / "cfg/datasets/coco.yaml")["names"]


RGB = Model("segment", "yolo26n-seg")
THERMAL = Model("thermal", "yolo_thermal")
SEGMENTATION = {"rgb": RGB, "thermal": THERMAL}
MODELS = {**SEGMENTATION, "detect": Model("detect", "yolo26n", "detect")}
