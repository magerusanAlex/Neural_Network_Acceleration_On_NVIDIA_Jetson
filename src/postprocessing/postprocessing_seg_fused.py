"""Lansare kernel de masti pe stream-ul CUDA curent, fara copii pe CPU."""
import ctypes as ct
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/preprocessing"))
from preprocessing_seg_fused import _Kernel

SOURCE = ROOT / "src/cuda/resize_threshold_crop.cu"
_KERNELS = {}


@torch.inference_mode()
def resize_threshold_crop(logits, boxes, shape=(640, 640)):
    if not logits.is_cuda or boxes.device != logits.device:
        raise ValueError("Logits si chenarele trebuie sa fie pe acelasi GPU.")
    if logits.dtype != torch.float32 or boxes.dtype != torch.float32:
        raise ValueError("Kernelul necesita FP32.")
    if logits.ndim != 3 or boxes.shape != (logits.shape[0], 4):
        raise ValueError("Forme asteptate: logits N,H,W si boxes N,4.")
    count, height, width = logits.shape
    out_h, out_w = shape
    if min(height, width, out_h, out_w) <= 0:
        raise ValueError("Dimensiuni spatiale invalide.")
    output = torch.empty((count, out_h, out_w), dtype=torch.uint8, device=logits.device)
    if count == 0:
        return output
    device = logits.device.index
    if device not in _KERNELS:
        with torch.cuda.device(device):
            _KERNELS[device] = _Kernel(device, SOURCE, b"resize_threshold_crop")
    kernel = _KERNELS[device]
    logits = logits.contiguous()
    boxes = boxes.contiguous()
    values = [ct.c_uint64(x.data_ptr()) for x in (logits, boxes, output)]
    values += [ct.c_int(x) for x in (count, height, width, out_h, out_w)]
    args = (ct.c_void_p * len(values))(*[ct.cast(ct.pointer(x), ct.c_void_p) for x in values])
    stream = torch.cuda.current_stream(device)
    with torch.cuda.device(device):
        kernel.check_driver(kernel.launch(kernel.function, (output.numel() + 255) // 256, 1, 1,
                                          256, 1, 1, 0, stream.cuda_stream, args, None))
    # Protejeaza si intrarile create pe alt stream fata de reciclarea allocatorului.
    logits.record_stream(stream)
    boxes.record_stream(stream)
    return output
