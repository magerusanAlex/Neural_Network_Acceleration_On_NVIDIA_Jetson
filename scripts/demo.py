"""Prezentare YOLO26n-seg pe secvențe FLIR, apoi măsurători fără afișarea cadrelor."""
import argparse
import csv
import gc
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils import YAML, ROOT as ULTRA_ROOT

import demo_ui as ui

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/inference"))
from benchmark_results import save_json, sha256
from benchmark_seg_pipeline import (ENGINE_DIR, FRAMES_DIR, PREPROCESSING, POSTPROCESSING,
                                    WEIGHTS, PyTorchReference, SegmentationPipeline)

SCENES = (
    ("Trafic de zi", "msNEBxJE5PPDqenBM", 6393),
    ("Bulevard la amurg", "RMxN6a4CcCeLGu4tA", 0),
    ("Pietoni sub pasaj", "msNEBxJE5PPDqenBM", 7880),
)
WINDOW = "SSC | YOLO26n-seg"
RATE = 25


def select_clips(args):
    dirs = [args.data_dir] if args.data_dir else [FRAMES_DIR, ROOT / "data/demo"]
    clips = {}
    for name, sequence, first in SCENES[:args.clips]:
        selected = {}
        for folder in dirs:
            for path in folder.glob(f"video-{sequence}-frame-*.jpg"):
                number = int(path.name.split("-")[3])
                if first <= number < first+args.frames:
                    if number in selected and selected[number].name != path.name:
                        raise ValueError(f"{name}: cadru duplicat {number}")
                    selected[number] = path
        if len(selected) != args.frames:
            raise FileNotFoundError(f"{name}: {len(selected)}/{args.frames} cadre. "
                                    "Copiază și data/demo sau folosește --data-dir cu setul FLIR complet.")
        clips[name] = [selected[n] for n in range(first, first+args.frames)]
    return clips


def decode(path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Nu pot citi {path}")
    return image


def pipeline_for(key):
    if key == "pytorch":
        return PyTorchReference()
    return SegmentationPipeline(key, preprocessing=PREPROCESSING, postprocessing=POSTPROCESSING)


def warmup(pipeline, images, count, key):
    for i in range(count):
        pipeline.run(images[i % len(images)])
    if key == "pytorch":
        model = pipeline.model.predictor.model
        if model.end2end or model.fp16:
            raise RuntimeError("Referința PyTorch trebuie să fie FP32 cu NMS.")


def times(timing, key):
    suffix = "ultralytics_ms" if key == "pytorch" else "stream_ms"
    return (timing["pipeline_wall_ms"], timing[f"preprocess_{suffix}"],
            timing[f"inference_{suffix}"], timing[f"postprocess_{suffix}"])


def closed():
    # Unele versiuni OpenCV pentru Linux nu implementează WND_PROP_VISIBLE.
    try:
        visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return False
    return visible == 0 or (sys.platform == "win32" and visible < 0)


def events(delay=1):
    key = cv2.waitKey(delay) & 255
    if key == 27 or closed():
        raise KeyboardInterrupt
    return key


def show(frame, delay=1, pause=False):
    cv2.imshow(WINDOW, frame)
    key = events(delay)
    if pause and key == 32:
        paused = frame.copy()
        cv2.rectangle(paused, (8, 670), (800, 720), (33, 20, 12), -1)
        cv2.putText(paused, "PAUZA   /   Spatiu pentru continuare", (32, 701),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (208, 234, 101), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, paused)
        while True:
            key = events(60)
            if key == 32:
                return True
    return False


def play_clip(pipeline, key, paths, name, position, names, args, writer):
    recent = deque(maxlen=30)
    elapsed = deque(maxlen=30)
    latency = []
    for i, path in enumerate(paths, 1):
        start = time.perf_counter()
        image = decode(path)
        boxes, masks, geometry, timing = pipeline.run(image)
        recent.append(times(timing, key))
        latency.append(recent[-1][0])
        if key == "pytorch" and masks is not None:
            masks = masks.data
        frame = ui.annotate(image, boxes, masks, geometry, names)
        if i == 1 or i % 5 == 0:
            shown = f"{RATE} FPS" if writer else (f"{1/np.mean(elapsed):.1f}" if elapsed else "—")
            panel = ui.live_panel(args.gpu, key, name, position, args.clips,
                                  np.mean(recent, axis=0), shown, bool(writer))
        canvas = ui.live_frame(panel, frame, i, len(paths), len(boxes))
        del boxes, masks
        if writer:
            writer.write(canvas)
        else:
            delay = max(1, round(1000 * (1/RATE - time.perf_counter() + start)))
            if not show(canvas, delay, pause=True):
                elapsed.append(time.perf_counter()-start)
    return {"backend": key, "scene": name, "processing_fps": 1000/float(np.mean(latency)),
            "last_display_fps": 1/float(np.mean(elapsed)) if elapsed else None}


def play(args, clips, keys):
    names = YAML.load(ULTRA_ROOT / "cfg/datasets/coco.yaml")["names"]
    writer = None
    if args.record:
        writer = cv2.VideoWriter(str(args.output / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 RATE, ui.SIZE)
        if not writer.isOpened():
            raise RuntimeError("Nu pot scrie demo.mp4. Verifică suportul video OpenCV.")
    live = []
    try:
        for key in keys:
            if not writer:
                show(ui.progress(args.gpu, "Pregătire", ui.LABELS[key],
                                 "Încarc modelul și pregătesc GPU-ul…", 0))
            pipeline = pipeline_for(key)
            warmup(pipeline, [decode(next(iter(clips.values()))[0])], args.warmup, key)
            for pos, (name, paths) in enumerate(clips.items(), 1):
                print(f"Video   {ui.LABELS[key]}   {name}", flush=True)
                live.append(play_clip(pipeline, key, paths, name, pos, names, args, writer))
                save_json(args.output / "live.json", live)
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()
        return writer
    except BaseException:
        if writer:
            writer.release()
        raise


def stats(samples):
    wall = np.array(samples)[:, 0]
    if not np.isfinite(wall).all() or np.any(wall <= 0):
        raise ValueError("Latență invalidă.")
    return {"mean_ms": float(wall.mean()), "p95_ms": float(np.percentile(wall, 95)),
            "fps": 1000 / float(wall.mean())}


def measure_clip(pipeline, key, paths, args):
    # Un singur clip decodat în memorie. I/O, interfața și logarea rămân în afara buclei.
    images = []
    for path in paths:
        images.append(decode(path))
        if args.gui and len(images) % 30 == 0:
            events()
    warmup(pipeline, images, args.warmup, key)
    rows = []
    for image in images:
        boxes, masks, _, timing = pipeline.run(image)
        rows.append(times(timing, key))
        del boxes, masks
        if args.gui and len(rows) % 30 == 0:
            events()
    return rows


def measure(args, clips, keys):
    samples = {key: {name: [] for name in clips} for key in keys}
    total = len(keys)*len(clips)*args.repeats
    done = 0
    with (args.output / "timings.csv").open("w", newline="", encoding="utf-8") as f:
        csv_out = csv.writer(f)
        csv_out.writerow(["backend", "repeat", "scene", "frame", "pipeline_ms",
                          "preprocess_ms", "inference_ms", "postprocess_ms"])
        for rep in range(args.repeats):
            offset = rep % len(keys)
            for key in keys[offset:] + keys[:offset]:
                pipeline = pipeline_for(key)
                for name, paths in clips.items():
                    if args.gui:
                        show(ui.progress(args.gpu, "Benchmark fără afișare video", ui.LABELS[key],
                                         f"{name}     •     Test {done+1} din {total}", done/total))
                    rows = measure_clip(pipeline, key, paths, args)
                    for path, row in zip(paths, rows):
                        csv_out.writerow([key, rep+1, name, path.name, *row])
                    f.flush()
                    samples[key][name].extend(rows)
                    done += 1
                    print(f"[{done}/{total}] {ui.LABELS[key]}   {name}   {stats(rows)['fps']:.2f} FPS", flush=True)
                del pipeline
                gc.collect()
                torch.cuda.empty_cache()
    results = {}
    for key in keys:
        row = stats([item for clip in samples[key].values() for item in clip])
        row["clips"] = [stats(clip) for clip in samples[key].values()]
        results[key] = row
        row["speedup"] = results[keys[0]]["mean_ms"] / row["mean_ms"]
    return results


@torch.inference_mode()
def main(args):
    clips = select_clips(args)
    artifacts = {p: ENGINE_DIR / f"yolo26n-seg_{p}.engine" for p in ("fp32", "fp16")}
    if not args.trt_only:
        artifacts = {"pytorch": WEIGHTS, **artifacts}
    for path in artifacts.values():
        if not path.is_file():
            raise FileNotFoundError(f"Lipsește {path}")
    keys = list(artifacts)
    args.gui = not (args.no_video or args.record)
    no_gui = any(line.strip().startswith("GUI:") and "NONE" in line
                 for line in cv2.getBuildInformation().splitlines())
    if args.gui and (no_gui or
                     (sys.platform.startswith("linux") and not os.getenv("DISPLAY")
                      and not os.getenv("WAYLAND_DISPLAY"))):
        raise RuntimeError("Folosește terminalul de pe monitorul Jetson cu OpenCV GUI sau adaugă --no-video.")
    if not args.no_video:
        ui.font(20, False)
        ui.font(20, True)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Alege alt --output. {args.output} conține deja rezultate.")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Rezultate: {args.output}", flush=True)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.gpu = torch.cuda.get_device_name(0)
    writer = None
    try:
        if args.gui:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, *ui.SIZE)
        if not args.no_video:
            writer = play(args, clips, keys)
        results = measure(args, clips, keys)
        report = {"gpu": args.gpu, "scenes": list(clips), "frames": args.frames,
                  "repeats": args.repeats, "warmup": args.warmup,
                  "scope": "Decoded frame to synchronized GPU predictions, no display, batch 1, 640x640.",
                  "aggregation": "Mean and p95 of all frame latencies. FPS = 1000/mean_ms.",
                  "stage_times": "CUDA events for TensorRT, Ultralytics timings for PyTorch.",
                  "artifacts": {k: sha256(v) for k, v in artifacts.items()},
                  "inputs": {name: [{"file": p.name, "sha256": sha256(p)} for p in paths]
                             for name, paths in clips.items()}, "results": results}
        save_json(args.output / "summary.json", report)
        for key, row in results.items():
            print(f"{ui.LABELS[key]:16} {row['fps']:7.2f} FPS   {row['mean_ms']:6.2f} ms   "
                  f"P95 {row['p95_ms']:6.2f} ms   {row['speedup']:.2f}x")
        try:
            final = ui.summary(report)
        except RuntimeError as error:
            if not args.no_video:
                raise
            print(f"CSV și JSON salvate. Grafic indisponibil. {error}")
            return
        ok, png = cv2.imencode(".png", final)
        if not ok:
            raise RuntimeError("Nu pot salva graficul final.")
        (args.output / "comparatie.png").write_bytes(png.tobytes())
        if writer:
            for _ in range(8*RATE):
                writer.write(final)
        if args.gui:
            cv2.imshow(WINDOW, final)
            print("Comparația este salvată. Apasă o tastă pentru închidere.", flush=True)
            while cv2.waitKey(100) < 0 and not closed():
                pass
    finally:
        if writer:
            writer.release()
        if args.gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-video", action="store_true", help="Doar măsurători, fără fereastră.")
    mode.add_argument("--record", action="store_true", help="Creează demo.mp4 în loc de fereastră.")
    parser.add_argument("--clips", type=int, choices=(2, 3), default=3)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--trt-only", action="store_true", help="Doar TensorRT FP32 și FP16.")
    parser.add_argument("--data-dir", type=Path, help="Directorul complet FLIR video_rgb_test/data.")
    parser.add_argument("--output", type=Path, default=Path.home() / "demo_yolo26" /
                        datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    if not 1 <= args.frames <= 150 or min(args.repeats, args.warmup) < 1:
        parser.error("Alege 1–150 cadre și valori pozitive pentru --warmup și --repeats.")
    try:
        main(args)
    except KeyboardInterrupt:
        sys.exit("Demonstrație oprită. Rezultatele parțiale sunt păstrate.")
