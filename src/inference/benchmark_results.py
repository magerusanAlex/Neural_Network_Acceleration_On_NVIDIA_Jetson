"""Salvare, reluare si transfer al rezultatelor, fara dependente CUDA."""
import hashlib
import json
import os
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def output_lock(folder):
    """Pe Jetson, protejeaza inclusiv initializarea primului checkpoint."""
    if os.name != "posix":
        yield
        return
    import fcntl
    fd = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Exista deja o rulare activa in acest director.")
        yield
    finally:
        os.close(fd)


@contextmanager
def atomic_file(path):
    # In acelasi director, astfel incat inlocuirea sa fie atomica.
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic_file(path) as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False).encode())


def read_prediction(path, num_classes=80):
    with np.load(path, allow_pickle=False) as data:
        boxes, packed, shape = data["boxes"], data["masks"], data["mask_shape"]
    n = len(boxes)
    if (boxes.shape != (n, 6) or n > 300 or not np.isfinite(boxes).all()
            or np.any((boxes[:, 4] < 0.25) | (boxes[:, 4] > 1))
            or np.any((boxes[:, 5] < 0) | (boxes[:, 5] >= num_classes) | (boxes[:, 5] % 1 != 0))):
        raise ValueError(f"Detectii invalide in {path}")
    # unpackbits(count=...) ar completa cu zerouri un vector prea scurt.
    if (not np.array_equal(shape, [n, 640, 640]) or packed.dtype != np.uint8
            or packed.shape != (n * 640 * 640 // 8,)):
        raise ValueError(f"Forma sau lungime incorecta pentru mastile din {path}")
    masks = np.unpackbits(packed).reshape(n, 640, 640).view(bool)
    if not masks.any(axis=(1, 2)).all():
        raise ValueError(f"Masca goala in {path}")
    return boxes, masks


def job_files(folder, backend, repeat, frames):
    yield folder / backend / f"run_{repeat}.json"
    if repeat == 1:
        for i in range(frames):
            yield folder / backend / "predictions" / f"frame_{i:04d}.npz"


def validate_job(files, backend, repeat, session):
    report = json.loads(files[0].read_text(encoding="utf-8"))
    names = [entry["file"] for entry in session["frame_manifest"]]
    if (report["backend"] != backend or report["repeat"] != repeat
            or report["frames"] != len(names) or report["frame_names"] != names
            or report["warmup"] != session["protocol"]["warmup"]
            or report["artifact_sha256"] != session["artifacts"][backend]):
        raise ValueError(f"Raport incompatibil: {files[0]}")
    rows = report["samples_ms"]
    if len(rows) != len(names):
        raise ValueError(f"Numar incorect de masuratori: {files[0]}")
    for key, stats in report["timings_ms"].items():
        values = np.asarray([row[key] for row in rows])
        if (not np.isfinite(values).all() or np.any(values < 0)
                or not np.allclose([values.mean(), np.median(values), np.percentile(values, 95)],
                                   [stats["mean"], stats["median"], stats["p95"]])):
            raise ValueError(f"Timpi invalizi pentru {key} in {files[0]}")
    latency = report["timings_ms"]["pipeline_wall_ms"]["mean"]
    if latency <= 0 or not np.isclose(1000 / latency, report["pipeline_fps"]):
        raise ValueError(f"FPS invalid in {files[0]}")
    num_classes = len(session["protocol"].get("classes", range(80)))
    for path in files[1:]:
        read_prediction(path, num_classes)
    return report["environment"]


class Progress:
    """Un checkpoint per configuratie si repetare, inclusiv predictiile la prima."""

    def __init__(self, folder, session):
        self.folder = folder
        self.path = folder / "progress.json"
        if self.path.is_file():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data["session"] != session:
                raise ValueError("Datele, mediul, codul sau parametrii difera. Alege alt --output.")
        elif any(folder.iterdir()):
            raise ValueError(f"{folder} contine deja date fara progress.json. Alege alt --output.")
        else:
            self.data = {"session": session, "completed": {}}
            save_json(self.path, self.data)

    def files(self, backend, repeat):
        return list(job_files(self.folder, backend, repeat,
                              len(self.data["session"]["frame_manifest"])))

    def complete(self, backend, repeat):
        saved = self.data["completed"].get(f"{backend}/{repeat}")
        if not saved:
            return False
        for path in self.files(backend, repeat):
            if not path.is_file() or sha256(path) != saved.get(path.relative_to(self.folder).as_posix()):
                print(f"Lipsa sau modificat: {path}. Refac {backend} #{repeat}.", flush=True)
                return False
        return True

    def record(self, backend, repeat):
        files = self.files(backend, repeat)
        env = validate_job(files, backend, repeat, self.data["session"])
        if env != self.data.setdefault("environment", env):
            raise ValueError("Mediul GPU s-a schimbat. Alege alt --output.")
        self.data["completed"][f"{backend}/{repeat}"] = {
            path.relative_to(self.folder).as_posix(): sha256(path) for path in files
        }
        save_json(self.path, self.data)


def export_results(progress, report, summary_name, archive_name):
    folder = progress.folder
    archive = folder / archive_name
    entries = [progress.path, folder / "benchmark.log", folder / summary_name]
    for backend in report["protocol"]["backends"]:
        for repeat in range(1, report["repeats"] + 1):
            if not progress.complete(backend, repeat):
                raise RuntimeError(f"Rezultate incomplete: {backend} #{repeat}. Reia comanda.")
            entries.extend(progress.files(backend, repeat))
    stems = ["consistency"]
    if "pytorch" in report["protocol"]["backends"]:
        stems.extend(["consistency_pytorch_fp32", "consistency_pytorch_fp16"])
    for stem in stems:
        entries.extend([folder / f"{stem}.json", folder / f"{stem}_details.txt"])
    save_json(folder / summary_name, report)
    with atomic_file(archive) as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as out:
            for path in entries:
                out.write(path, path.relative_to(folder).as_posix())
        stream.seek(0)
        with zipfile.ZipFile(stream) as check:
            if len(check.namelist()) != len(entries) or check.testzip() is not None:
                raise RuntimeError("Verificarea arhivei ZIP a esuat. Reia comanda.")
    print(f"ZIP verificat ({len(entries)} fisiere): {archive}", flush=True)
