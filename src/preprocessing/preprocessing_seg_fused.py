"""Compilează kernelul .cu cu NVRTC și îl lansează pe stream-ul PyTorch curent.

Nu necesită nvcc/MSVC. Folosește compilatorul NVRTC și driverul CUDA existente.
Modulul compilat este păstrat pe durata procesului; compilarea nu intră în benchmark.
"""
import ctypes as ct
import ctypes.util
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/cuda/letterbox_rgb_chw.cu"
_KERNELS = {}
_DLL_DIRS = []
CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222


def _bind(library, name, arguments, result=ct.c_int):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function


class _Kernel:
    def __init__(self, device, source=SOURCE, name=b"letterbox_rgb_chw"):
        torch.cuda.set_device(device)
        torch.empty(1, device=f"cuda:{device}")  # initialize the PyTorch CUDA context
        libdir = Path(torch.__file__).parent / "lib"
        if os.name == "nt":
            _DLL_DIRS.append(os.add_dll_directory(str(libdir)))
            candidates = sorted(libdir.glob("nvrtc64_*.dll"))
            if not candidates:
                raise RuntimeError("NVRTC lipsește din torch/lib.")
            self.nvrtc = ct.CDLL(str(candidates[0]))
            self.driver = ct.WinDLL("nvcuda.dll")
        else:
            candidates = list(libdir.glob("libnvrtc.so*"))
            candidates += list((libdir.parent.parent / "nvidia/cuda_nvrtc/lib").glob("libnvrtc.so*"))
            library = str(candidates[0]) if candidates else ctypes.util.find_library("nvrtc")
            if not library:
                raise RuntimeError("NVRTC nu este disponibil în acest mediu Linux.")
            self.nvrtc = ct.CDLL(library)
            self.driver = ct.CDLL("libcuda.so.1")
        self.nv_error = _bind(self.nvrtc, "nvrtcGetErrorString", [ct.c_int], ct.c_char_p)
        vp = ct.c_void_p
        pp = ct.POINTER(vp)
        self.driver_error = _bind(self.driver, "cuGetErrorString", [ct.c_int, ct.POINTER(ct.c_char_p)])
        init = _bind(self.driver, "cuInit", [ct.c_uint])
        load = _bind(self.driver, "cuModuleLoadData", [pp, vp])
        get_function = _bind(self.driver, "cuModuleGetFunction", [pp, vp, ct.c_char_p])
        self.launch = _bind(self.driver, "cuLaunchKernel", [vp] + [ct.c_uint] * 7 + [vp, pp, pp])
        self.check_driver(init(0))

        major, minor = torch.cuda.get_device_capability(device)
        capability = f"{major}{minor}"
        self.module = vp()
        self.function = vp()
        ptx = self._compile(source, f"compute_{capability}", "PTX")
        status = load(ct.byref(self.module), ptx)
        if status == CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
            # Driverul poate încărca binarul pentru GPU fără să compileze PTX-ul.
            architecture = f"sm_{capability}"
            try:
                cubin = self._compile(source, architecture, "CUBIN")
                self.check_driver(load(ct.byref(self.module), cubin))
            except (RuntimeError, AttributeError) as error:
                raise RuntimeError(
                    f"{source.name}: PTX incompatibil (CUDA 222); "
                    f"încărcarea CUBIN pentru {architecture} a eșuat: {error}"
                ) from error
            print(f"{source.name}: încărcat CUBIN pentru {architecture} (CUDA 222).", flush=True)
        else:
            self.check_driver(status)
        self.check_driver(get_function(ct.byref(self.function), self.module, name))

    def _compile(self, source, architecture, kind):
        vp = ct.c_void_p
        pp = ct.POINTER(vp)
        chars = ct.POINTER(ct.c_char_p)
        create = _bind(self.nvrtc, "nvrtcCreateProgram", [pp, ct.c_char_p, ct.c_char_p, ct.c_int, chars, chars])
        compile_program = _bind(self.nvrtc, "nvrtcCompileProgram", [vp, ct.c_int, chars])
        log_size = _bind(self.nvrtc, "nvrtcGetProgramLogSize", [vp, ct.POINTER(ct.c_size_t)])
        get_log = _bind(self.nvrtc, "nvrtcGetProgramLog", [vp, vp])
        code_size = _bind(self.nvrtc, f"nvrtcGet{kind}Size", [vp, ct.POINTER(ct.c_size_t)])
        get_code = _bind(self.nvrtc, f"nvrtcGet{kind}", [vp, vp])
        destroy = _bind(self.nvrtc, "nvrtcDestroyProgram", [pp])
        program = vp()
        self.check_nv(create(ct.byref(program), source.read_bytes(), source.name.encode(), 0, None, None))
        try:
            # Fără fast-math; evităm fuziunea FMA pentru a limita schimbarea rotunjirii.
            options = (ct.c_char_p * 3)(f"--gpu-architecture={architecture}".encode(),
                                       b"--std=c++11", b"--fmad=false")
            status = compile_program(program, len(options), options)
            if status:
                length = ct.c_size_t()
                self.check_nv(log_size(program, ct.byref(length)))
                log = ct.create_string_buffer(length.value)
                self.check_nv(get_log(program, log))
                raise RuntimeError(log.value.decode(errors="replace"))
            length = ct.c_size_t()
            self.check_nv(code_size(program, ct.byref(length)))
            if not length.value:
                raise RuntimeError(f"NVRTC nu a generat cod {kind} pentru {architecture}.")
            code = ct.create_string_buffer(length.value)
            self.check_nv(get_code(program, code))
            return code
        finally:
            destroy(ct.byref(program))

    def check_nv(self, status):
        if status:
            raise RuntimeError(self.nv_error(status).decode())

    def check_driver(self, status):
        if status:
            message = ct.c_char_p()
            self.driver_error(status, ct.byref(message))
            raise RuntimeError(f"CUDA {status}: {message.value!r}")

    def run(self, source, output, height, width, resized_h, resized_w, top, left, size):
        values = [ct.c_uint64(source.data_ptr()), ct.c_uint64(output.data_ptr())]
        values += [ct.c_int(x) for x in (height, width, resized_h, resized_w, top, left, size)]
        arguments = (ct.c_void_p * len(values))(*[ct.cast(ct.pointer(x), ct.c_void_p) for x in values])
        stream = torch.cuda.current_stream(source.device)
        self.check_driver(self.launch(self.function, (size * size + 255) // 256, 1, 1,
                                      256, 1, 1, 0, stream.cuda_stream, arguments, None))


@torch.inference_mode()
def preprocess_fused(image):
    """Aceeași interfață ca preprocess_gpu; un transfer H2D și un singur kernel."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Imaginea trebuie să fie HWC BGR uint8.")
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Imagine goală.")
    device = torch.cuda.current_device()
    if device not in _KERNELS:
        _KERNELS[device] = _Kernel(device)
    size = 640
    scale = min(size / height, size / width)
    new_width = max(round(width * scale), 1)
    new_height = max(round(height * scale), 1)
    pad_x, pad_y = (size - new_width) / 2, (size - new_height) / 2
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    source = torch.from_numpy(np.ascontiguousarray(image)).to(f"cuda:{device}")
    output = torch.empty((1, 3, size, size), device=source.device, dtype=torch.float32)
    _KERNELS[device].run(source, output, height, width, new_height, new_width, top, left, size)
    # source a fost alocat pe același stream: allocatorul PyTorch îi păstrează
    # ordinea de utilizare la reciclare, chiar dacă lansarea este asincronă.
    return output, {"original_shape": (height, width), "resized_shape": (new_height, new_width),
                    "scale": scale, "padding": (left, top, right, bottom)}
