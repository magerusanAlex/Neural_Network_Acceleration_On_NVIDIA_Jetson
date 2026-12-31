"""Afișajul prezentării. Toată desenarea are loc după sincronizarea GPU."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (1280, 720)
BG, PANEL, LINE = "#0c1421", "#152233", "#293b50"
TEXT, DIM, MINT = "#f4f8fc", "#a9bed1", "#65ead0"
LABELS = {"pytorch": "PyTorch FP32", "fp32": "TensorRT FP32", "fp16": "TensorRT FP16"}
COLORS = {"pytorch": "#bbadff", "fp32": "#70bdff", "fp16": MINT}
CLASSES = {"person": ("pieton", (100, 222, 255)), "bicycle": ("bicicleta", (219, 171, 255)),
           "car": ("auto", (197, 230, 57)), "motorcycle": ("moto", (120, 166, 255)),
           "bus": ("autobuz", (255, 180, 95)), "truck": ("camion", (255, 190, 110)),
           "traffic light": ("semafor", (132, 248, 145)), "stop sign": ("stop", (124, 129, 255))}


@lru_cache(None)
def font(size, bold):
    for path in (Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf"),
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                 "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    raise RuntimeError("Instaleaza fonts-dejavu-core pentru afisarea prezentarii.")


def text(draw, x, y, value, size=19, color=TEXT, bold=False, right=False):
    draw.text((x, y), str(value), fill=color, font=font(size, bold), anchor="rm" if right else "lm")


def header(gpu, phase):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    for i, h in enumerate((12, 21, 30)):
        d.rounded_rectangle((32 + i * 10, 52 - h, 38 + i * 10, 52), 2, MINT)
    text(d, 74, 37, "YOLO26n-seg", 25, bold=True)
    text(d, 288, 38, phase, 18, DIM)
    text(d, 1246, 37, gpu, 19, MINT, True, True)
    d.line((32, 73, 1248, 73), fill=LINE, width=2)
    return im, d


def bgr(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def annotate(image, boxes, masks, geometry, names):
    """Chenarele sunt deja în coordonatele originale. Scoatem padding-ul măștilor."""
    h, w = image.shape[:2]
    ratio = min(752 / w, 524 / h)
    width, height = round(w * ratio), round(h * ratio)
    frame = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if not len(boxes):
        return frame
    boxes = boxes.cpu().numpy()
    masks = masks.cpu().numpy()
    if masks.shape != (len(boxes), 640, 640):
        raise ValueError(f"Dimensiune măști neașteptată: {masks.shape}")
    if geometry is None:
        scale = min(640 / h, 640 / w)
        rh, rw = round(h * scale), round(w * scale)
        left, top = (640 - rw) // 2, (640 - rh) // 2
    else:
        rh, rw = geometry["resized_shape"]
        left, top = geometry["padding"][:2]
    ids = np.zeros((640, 640), np.uint8)
    palette = np.zeros((256, 3), np.uint8)
    for box, mask in zip(boxes[::-1], masks[::-1]):
        cls = int(box[5])
        ids[mask.astype(bool, copy=False)] = cls + 1
        palette[cls + 1] = CLASSES.get(names[cls], ("", (214, 159, 255)))[1]
    ids = cv2.resize(ids[top:top+rh, left:left+rw], (width, height), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(frame, 0.53, palette[ids], 0.47, 0)
    cv2.copyTo(blended, ids, frame)
    labels = []
    for x1, y1, x2, y2, score, cls in boxes:
        cls = int(cls)
        label = CLASSES.get(names[cls], (names[cls], None))[0]
        color = palette[cls + 1].tolist()
        x, y, r, bottom = (round(float(v) * ratio) for v in (x1, y1, x2, y2))
        cv2.rectangle(frame, (x, y), (r, bottom), color, 1, cv2.LINE_AA)
        if (r - x < 20 and bottom - y < 28) or len(labels) >= 6:
            continue
        tag = f"{label} {score:.0%}"
        tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, .43, 1)[0][0]
        x, y = min(x, width - tw - 9), max(y, 20)
        if any(x < x0 + w0 + 12 and x + tw + 12 > x0 and abs(y-y0) < 24
               for x0, y0, w0, *_ in labels):
            continue
        labels.append((x, y, tw, tag, color))
    for x, y, tw, tag, color in labels:
        cv2.rectangle(frame, (x, y-20), (x+tw+8, y), color, -1)
        cv2.putText(frame, tag, (x+4, y-6), cv2.FONT_HERSHEY_SIMPLEX, .43,
                    (19, 20, 26), 1, cv2.LINE_AA)
    return frame


def live_panel(gpu, backend, scene, position, total, stats, shown, recorded):
    im, d = header(gpu, "Segmentare video" if recorded else "Segmentare în timp real")
    accent = COLORS[backend]
    text(d, 32, 111, scene, 24, bold=True)
    text(d, 784, 111, f"Secvența {position} / {total}", 17, DIM, right=True)
    d.rounded_rectangle((814, 96, 1248, 653), 20, PANEL)
    text(d, 844, 139, LABELS[backend], 30, accent, True)
    text(d, 844, 196, "FPS PROCESARE", 16, DIM, True)
    text(d, 840, 252, f"{1000 / stats[0]:.1f}", 72, TEXT, True)
    text(d, 1218, 249, f"{stats[0]:.2f} ms", 25, accent, True, True)
    d.line((844, 311, 1218, 311), fill=LINE, width=2)
    rows = [("Preprocesare", f"{stats[1]:.2f} ms"), ("Inferență", f"{stats[2]:.2f} ms"),
            ("Postprocesare", f"{stats[3]:.2f} ms")]
    for i, (label, value) in enumerate(rows):
        text(d, 844, 348+i*45, label, 21, DIM)
        text(d, 1218, 348+i*45, value, 21, TEXT, True, True)
    d.line((844, 479, 1218, 479), fill=LINE, width=2)
    text(d, 844, 519, "Redare video" if recorded else "FPS afișare (max. 25)", 21, DIM)
    text(d, 1218, 519, shown, 21, TEXT, True, True)
    text(d, 844, 573, "Intrare", 18, DIM)
    text(d, 1218, 573, "640 × 640   /   batch 1", 18, right=True)
    text(d, 844, 617, "Medie mobilă pe cel mult 30 de cadre", 16, DIM)
    text(d, 1246, 688, "Înregistrare" if recorded else "Spațiu   Pauză     •     Esc   Ieșire",
         16, DIM, right=True)
    return bgr(im)


def live_frame(panel, frame, index, count, objects):
    canvas = panel.copy()
    h, w = frame.shape[:2]
    y, x = 129 + (524-h)//2, 32 + (752-w)//2
    canvas[y:y+h, x:x+w] = frame
    cv2.rectangle(canvas, (32, 665), (784, 669), (80, 59, 41), -1)
    cv2.rectangle(canvas, (32, 665), (32 + round(752*index/count), 669), (208, 234, 101), -1)
    cv2.putText(canvas, f"Cadru {index:03d} / {count}      {objects} obiecte", (32, 699),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (211, 191, 170), 1, cv2.LINE_AA)
    return canvas


def progress(gpu, phase, title, caption, fraction):
    im, d = header(gpu, phase)
    text(d, 94, 285, title, 40, bold=True)
    text(d, 94, 353, caption, 23, DIM)
    d.rounded_rectangle((94, 425, 1186, 434), 4, LINE)
    if fraction:
        d.rounded_rectangle((94, 425, 94+round(1092*fraction), 434), 4, MINT)
    return bgr(im)


def summary(report):
    im, d = header(report["gpu"], "Benchmark fără afișare video")
    values, scenes = report["results"], report["scenes"]
    text(d, 32, 124, "Performanță pe aceleași cadre", 33, bold=True)
    repeats = "1 rulare" if report["repeats"] == 1 else f"{report['repeats']} rulări"
    text(d, 1246, 126, f"{len(scenes)} clipuri  ×  {report['frames']} cadre  ×  {repeats}",
         18, DIM, right=True)
    for x, name in [(52, "CONFIGURAȚIE"), (365, "FPS PROCESARE"), (850, "MEDIE"),
                    (1030, "P95"), (1228, "SPEEDUP")]:
        text(d, x, 193, name, 16, DIM, True, x > 500)
    peak = max(row["fps"] for row in values.values())
    for i, (key, row) in enumerate(values.items()):
        color = COLORS[key]
        y = 250 + i*74
        d.rounded_rectangle((32, y-31, 1248, y+31), 10, PANEL)
        text(d, 52, y, LABELS[key], 23, color, True)
        end = 365 + round(234*row["fps"]/peak)
        d.rounded_rectangle((365, y-8, end, y+8), 5, color)
        text(d, 706, y, f"{row['fps']:.2f}", 23, bold=True, right=True)
        text(d, 850, y, f"{row['mean_ms']:.2f} ms", 20, right=True)
        text(d, 1030, y, f"{row['p95_ms']:.2f} ms", 20, right=True)
        text(d, 1228, y, f"{row['speedup']:.2f}×", 24, color, True, True)
    text(d, 52, 476, "FPS PE SECVENȚĂ", 16, DIM, True)
    for i, key in enumerate(values):
        text(d, 647+285*i, 476, LABELS[key], 18, COLORS[key], True, True)
    for j, scene in enumerate(scenes):
        y = 518 + 44*j
        text(d, 52, y, scene, 20)
        for i, row in enumerate(values.values()):
            text(d, 647+285*i, y, f"{row['clips'][j]['fps']:.2f}", 20, right=True)
    d.line((32, 648, 1248, 648), fill=LINE, width=2)
    text(d, 32, 683, f"Referință   {LABELS[next(iter(values))]}     •     {report['warmup']} cadre de încălzire excluse",
         17, DIM)
    text(d, 1246, 683, "640 × 640   /   batch 1", 17, DIM, right=True)
    return bgr(im)
