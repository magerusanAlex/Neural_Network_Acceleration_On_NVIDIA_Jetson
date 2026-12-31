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
        nc=prediction.shape[1] - 4 - prototypes.shape[1],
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

@torch.inference_mode()
def postprocess_seg_gpu(outputs, original_shape, implementation="torch"):
    """Postprocesare pe CUDA; chenarele și măștile rămân pe GPU."""
    import torch.nn.functional as F
    from torchvision.ops import nms as cuda_nms
    if implementation not in {"torch", "fused"}:
        raise ValueError("Postprocesare necunoscuta.")

    prediction = outputs["output0"]
    prototypes = outputs["output1"]
    if not isinstance(prediction, torch.Tensor) or not prediction.is_cuda:
        raise ValueError("Ieșirile TensorRT trebuie să fie tensori CUDA.")
    if prototypes.device != prediction.device:
        raise ValueError("Ieșirile trebuie să fie pe același dispozitiv CUDA.")
    # 4 box coordinates, class scores, then 32 mask coefficients.
    if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[2] != 8400 or prediction.shape[1] <= 36:
        raise ValueError(f"Formă neașteptată: {tuple(prediction.shape)}")
    if tuple(prototypes.shape) != (1, 32, 160, 160):
        raise ValueError(f"Formă neașteptată: {tuple(prototypes.shape)}")

    mask_start = prediction.shape[1] - 32
    candidates = prediction[0].transpose(0, 1)
    scores, classes = candidates[:, 4:mask_start].max(dim=1)
    selected = scores > 0.25
    candidates = candidates[selected].float()
    scores = scores[selected].float()
    classes = classes[selected]

    if candidates.shape[0] == 0:
        return (
            torch.empty((0, 6), device=prediction.device),
            torch.empty((0, 640, 640), dtype=torch.bool, device=prediction.device),
        )

    # xywh -> xyxy, fără să modificăm ieșirea TensorRT.
    boxes = torch.empty_like(candidates[:, :4])
    boxes[:, :2] = candidates[:, :2] - candidates[:, 2:4] / 2
    boxes[:, 2:] = candidates[:, :2] + candidates[:, 2:4] / 2

    # Deplasarea pe clasă împiedică suprimarea între clase diferite.
    nms_boxes = boxes + classes[:, None].float() * 7680
    indices = cuda_nms(nms_boxes, scores, 0.7)[:300]
    boxes = boxes[indices]
    scores = scores[indices]
    classes = classes[indices]
    coefficients = candidates[indices, mask_start:]

    # Reconstrucție pe GPU: coeficienți @ prototipuri, interpolare,
    # binarizare și decupare la chenar, în ordinea referinței instalate.
    logits = coefficients @ prototypes[0].float().reshape(32, -1)
    logits = logits.reshape(-1, 160, 160)
    if implementation == "fused":
        from postprocessing_seg_fused import resize_threshold_crop
        masks = resize_threshold_crop(logits, boxes)
    else:
        logits = F.interpolate(
            logits[None], size=(640, 640), mode="bilinear", align_corners=False
        )[0]
        masks = ops.crop_mask((logits > 0).to(torch.uint8), boxes)
    boxes = ops.scale_boxes((640, 640), boxes, original_shape)

    keep = masks.amax(dim=(-2, -1)) > 0
    detections = torch.cat(
        (boxes, scores[:, None], classes[:, None].float()), dim=1
    )
    return detections[keep], masks[keep].bool()
