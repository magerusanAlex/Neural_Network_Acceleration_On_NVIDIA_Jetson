"""Măsoară măștile pe testul v1 regrupat și detecțiile pe cele 8 filmări independente."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT / "runtime"), YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false", MPLBACKEND="Agg",
                  MPLCONFIGDIR=str(ROOT / "runtime/mpl"))

import numpy as np
from ultralytics import YOLO

from prepare import CLASSES, FLIR


def independent_frames(folder):
    with (ROOT / "dataset/manifest.csv").open(encoding="utf-8") as file:
        used_videos = {row["video_id"] for row in csv.DictReader(file)}
    data = json.loads((folder / "coco.json").read_bytes())
    categories = {item["id"]: FLIR[item["name"]] for item in data["categories"] if item["name"] in FLIR}
    groups = defaultdict(list)
    labels = defaultdict(list)
    for frame in data["images"]:
        groups[frame["extra_info"]["video_id"]].append(frame)
    if used_videos.intersection(groups):
        raise ValueError("O filmare din test se regăsește în setul de pregătire.")
    for obj in data["annotations"]:
        if obj["category_id"] in categories and not obj.get("iscrowd"):
            x, y, w, h = obj["bbox"]
            labels[obj["image_id"]].append((categories[obj["category_id"]], np.array([x, y, x + w, y + h])))
    samples = []
    for key, group in sorted(groups.items()):
        frames = sorted(group, key=lambda x: x["file_name"])
        for index in np.linspace(0, len(frames) - 1, min(10, len(frames))).round().astype(int):
            image = frames[index]
            samples.append((folder / image["file_name"], labels[image["id"]]))
    return samples


def iou(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return intersection / max(union, 1e-10)


def score_boxes(weights, samples):
    model = YOLO(str(weights))
    stats = {name: Counter(tp=0, fp=0, fn=0) for name in CLASSES}
    for path, labels in samples:
        result = model.predict(str(path), device=0, imgsz=640, rect=False, conf=0.25,
                               iou=0.7, nms=True, max_det=300, verbose=False)[0]
        remaining = list(labels)
        for box in sorted(result.boxes.data.cpu().numpy(), key=lambda row: -row[4]):
            name = model.names[int(box[5])]
            if name not in stats:
                continue
            matches = [(iou(box[:4], ref), i) for i, (label, ref) in enumerate(remaining) if label == name]
            overlap, index = max(matches, default=(0, None), key=lambda pair: pair[0])
            if overlap >= 0.5:
                remaining.pop(index)
                stats[name]["tp"] += 1
            else:
                stats[name]["fp"] += 1
        for label, _ in remaining:
            stats[label]["fn"] += 1
    totals = sum(stats.values(), Counter())
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    return dict(model=weights.name, per_class=stats, total=dict(tp=tp, fp=fp, fn=fn),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--flir", type=Path, required=True, help="Folderul video_thermal_test din FLIR")
    parser.add_argument("--reference", type=Path, help="Opțional, best.pt din v1")
    args = parser.parse_args()
    model = YOLO(str(args.weights))
    if model.task != "segment" or list(model.names.values()) != CLASSES:
        raise ValueError("Modelul trebuie să segmenteze cele cinci clase termice.")
    result = model.val(data=str(ROOT / "dataset/data.yaml"), split="test", device=0, imgsz=640,
                       batch=1, rect=False, nms=True, conf=0.001, iou=0.7, workers=0,
                       plots=False, verbose=False, project=str(ROOT / "runs"), name="test_thermal")
    samples = independent_frames(args.flir)
    report = {
        "masks_test": {"images": len(result.seg.image_metrics), "objects": int(sum(result.nt_per_class)),
                       "mAP50": float(result.seg.map50), "mAP50_95": float(result.seg.map)},
        "independent_boxes": {"frames": len(samples), "conf": 0.25, "match_iou": 0.5, "nms_iou": 0.7,
                              "thermal": score_boxes(args.weights, samples)},
    }
    if args.reference:
        report["independent_boxes"]["reference"] = score_boxes(args.reference, samples)
    output = args.weights.with_suffix(".metrics.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
