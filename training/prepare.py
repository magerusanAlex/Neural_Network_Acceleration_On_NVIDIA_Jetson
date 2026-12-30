"""Combină poligoanele v1 și chenarele FLIR v2, cu separare pe filmări."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image
import yaml

HERE = Path(__file__).resolve().parent
CLASSES = ["bicycle", "car", "motorcycle", "person", "traffic light"]
FLIR = {"bike": "bicycle", "car": "car", "motor": "motorcycle",
        "person": "person", "light": "traffic light"}
VALID_VIDEOS = {"2SReBn5LtAkL5HMj2", "aMQG7QCtJKfnEdue5"}
TEST_VIDEOS = {"2rsjnZFyGQGeynfbv"}


def video(path):
    source, separator, _ = path.name.partition("-frame-")
    if not separator or not source.startswith("video-"):
        raise ValueError(f"Nume FLIR necunoscut: {path.name}")
    return source[6:]


def prepare(v1, v2, coco, out):
    names = yaml.safe_load((v1 / "data.yaml").read_bytes())["names"]
    if names != CLASSES:
        raise ValueError("Verifică ordinea claselor în data.yaml din v1.")
    counts = defaultdict(Counter)
    videos = {}
    hashes = set()
    manifest = []

    def add(image, rows, group):
        source = video(image)
        if videos.setdefault(source, group) != group:
            raise ValueError(f"Filmarea {source} apare în două subseturi.")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes or not rows:
            raise ValueError(f"Cadru duplicat sau fără etichete: {image}")
        hashes.add(digest)
        with Image.open(image) as frame:
            frame.load()
        for folder in ("images", "labels"):
            (out / group / folder).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, out / group / "images" / image.name)
        label = out / group / "labels" / (image.stem + ".txt")
        label.write_text("\n".join(rows) + "\n", encoding="utf-8")
        counts[group]["images"] += 1
        counts[group].update(CLASSES[int(row.split()[0])] for row in rows)
        manifest.append((group, source, image.name, len(rows), digest))

    for split in ("train", "valid", "test"):
        for image in sorted((v1 / split / "images").glob("*.jpg")):
            source = video(image)
            if source in TEST_VIDEOS:
                group = "test"
            elif source in VALID_VIDEOS:
                group = "val"
            elif split == "test":
                # Nu antrenăm pe cadrele rezervate anterior pentru test.
                continue
            else:
                group = "train"
            label = v1 / split / "labels" / (image.stem + ".txt")
            rows = []
            for row in label.read_text(encoding="utf-8-sig").splitlines():
                fields = row.split()
                if not fields or len(fields) == 5:
                    continue
                if (len(fields) < 7 or len(fields) % 2 == 0 or int(fields[0]) not in range(5)
                        or any(not 0 <= float(value) <= 1 for value in fields[1:])):
                    raise ValueError(f"Poligon invalid: {label}")
                rows.append(row.strip())
            if rows:
                add(image, rows, group)

    metadata = json.loads(coco.read_bytes())
    ids = {c["id"]: CLASSES.index(FLIR[c["name"]]) for c in metadata["categories"]
           if c["name"] in FLIR}
    if set(ids.values()) != set(range(5)):
        raise ValueError("Lipsesc categorii FLIR.")
    frames = {Path(i["file_name"]).name: i for i in metadata["images"]}
    boxes = defaultdict(list)
    for obj in metadata["annotations"]:
        if obj["category_id"] in ids and not obj.get("iscrowd"):
            boxes[obj["image_id"]].append(obj)
    for image in sorted(v2.glob("*.jpg")):
        info = frames[image.name]
        with Image.open(image) as frame:
            w, h = frame.size
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Dimensiune diferită față de FLIR: {image}")
        rows = []
        for obj in boxes[info["id"]]:
            x, y, width, height = obj["bbox"]
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + width, w), min(y + height, h)
            if x1 >= x2 or y1 >= y2:
                raise ValueError(f"Chenar invalid: {image}")
            coords = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
            rows.append(str(ids[obj["category_id"]]) + " " + " ".join(f"{n:.8f}" for n in coords))
        add(image, list(dict.fromkeys(rows)), "boxes")
    if counts["boxes"]["images"] != 100 or not all(counts[g]["images"] for g in ("train","val","test")):
        raise ValueError("Verifică sursele v1 și cele 100 de cadre din v2.")
    config = {"train": "train/images", "val": "val/images", "test": "test/images", "names": CLASSES}
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (out / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["subset", "video_id", "image", "instances", "sha256"])
        writer.writerows(manifest)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        staging = Path(tmp) / "dataset"
        prepare(args.v1, args.v2, args.coco, staging)
        staging.rename(HERE / "dataset")
