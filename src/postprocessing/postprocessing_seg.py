import numpy as np
import torch

from ultralytics.utils import nms, ops


def postprocess_seg(outputs, original_shape):
    # Copiem deoarece NMS poate modifica tensorul primit.
    prediction = torch.from_numpy(outputs["output0"].copy())
    prototypes = torch.from_numpy(outputs["output1"].copy())

    detections = nms.non_max_suppression(
        prediction,
        conf_thres=0.25,
        iou_thres=0.7,
        nc=80,
        max_det=300,
        end2end=False,
    )[0]

    if len(detections) == 0:
        return (
            np.empty((0, 6), dtype=np.float32),
            np.empty((0, 640, 640), dtype=bool),
        )

    # Măștile se reconstruiesc înainte de scalarea chenarelor.
    masks = ops.process_mask(
        prototypes[0],
        detections[:, 6:],
        detections[:, :4],
        (640, 640),
        upsample=True,
    )

    detections[:, :4] = ops.scale_boxes(
        (640, 640),
        detections[:, :4],
        original_shape,
    )

    # Același comportament ca predictorul Ultralytics:
    # eliminăm detecțiile cu măști complet goale.
    keep = masks.amax(dim=(-2, -1)) > 0

    boxes = detections[keep, :6].numpy()
    masks = masks[keep].numpy().astype(bool)

    return boxes, masks