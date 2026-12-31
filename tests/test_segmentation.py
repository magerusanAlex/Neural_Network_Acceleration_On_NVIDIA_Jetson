"""Regression checks for the two raw YOLO heads. No trained weights required."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "inference"), str(SRC / "postprocessing")]
from flir_frames import get_frames
from model_config import RGB, THERMAL
from postprocessing_seg import postprocess_seg, postprocess_seg_gpu


def predictions(spec):
    """Two overlapping classes, a duplicate, and an empty mask."""
    outputs = {key: np.zeros(shape, np.float32) for key, shape in spec.output_shapes.items()}
    pred = outputs["output0"][0]
    pred[:4, :4] = np.array([320, 320, 160, 80])[:, None]
    pred[4, :2] = [0.95, 0.80]
    pred[4 + spec.num_classes - 1, 2] = 0.90
    pred[5, 3] = 0.85
    pred[-32, :3] = 1
    outputs["output1"][0, 0] = 1
    return outputs


class SegmentationTests(unittest.TestCase):
    def test_class_and_mask_boundaries(self):
        for spec, last in ((RGB, 79), (THERMAL, 4)):
            with self.subTest(model=spec.stem):
                boxes, masks = postprocess_seg(predictions(spec), (640, 640))
                np.testing.assert_array_equal(boxes[:, 5], [0, last])
                np.testing.assert_array_equal(masks.sum(axis=(1, 2)), [12800, 12800])

    def test_no_detections(self):
        outputs = predictions(THERMAL)
        outputs["output0"].fill(0)
        boxes, masks = postprocess_seg(outputs, (512, 640))
        self.assertEqual(boxes.shape, (0, 6))
        self.assertEqual(masks.shape, (0, 640, 640))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_masks_match_cpu(self):
        for spec in (RGB, THERMAL):
            outputs = predictions(spec)
            expected = postprocess_seg(outputs, (512, 640))
            tensors = {k: torch.from_numpy(v).cuda() for k, v in outputs.items()}
            actual = postprocess_seg_gpu(tensors, (512, 640), implementation="fused")
            for ref, gpu in zip(expected, actual):
                np.testing.assert_array_equal(ref, gpu.cpu().numpy())

    def test_frame_order_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("video-X-frame-10-a.jpg", "video-X-frame-2-b.jpg", "video-Y-frame-1-a.jpg"):
                (folder / name).touch()
            paths = get_frames(folder, "video-X", 2)
            self.assertEqual(paths[0].name, "video-X-frame-2-b.jpg")
            (folder / "video-X-frame-2-c.jpg").touch()
            with self.assertRaises(RuntimeError):
                get_frames(folder, "video-X", 2)


if __name__ == "__main__":
    unittest.main()
