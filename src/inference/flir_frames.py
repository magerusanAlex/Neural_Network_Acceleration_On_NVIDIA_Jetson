"""Read the same ordered FLIR frames for every backend."""
import re

from model_config import RGB


def numbered_frames(folder, sequence, limit):
    pattern = re.compile(rf"^{re.escape(sequence)}-frame-(\d+)-")
    frames = []
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if path.is_file() and match and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            frames.append((int(match.group(1)), path))
    frames.sort()
    selected = frames[:limit]
    if len(selected) != limit:
        raise RuntimeError(f"{folder}: {len(selected)}/{limit} cadre gasite pentru {sequence}.")
    if len({number for number, _ in selected}) != limit:
        raise RuntimeError(f"Numere duplicate in secventa {sequence}.")
    return selected


def get_frames(folder=RGB.frames, sequence=RGB.sequence, limit=150):
    return [path for _, path in numbered_frames(folder, sequence, limit)]
