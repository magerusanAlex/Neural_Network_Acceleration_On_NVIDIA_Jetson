"""YOLO26n-seg preantrenat, adaptat local pentru FLIR cu două tipuri de etichete."""
import argparse
from copy import copy
from itertools import zip_longest
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT / "runtime"), YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false", WANDB_MODE="disabled", MPLBACKEND="Agg",
                  MPLCONFIGDIR=str(ROOT / "runtime/mpl"))

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils.loss import E2ELoss, SegmentLoss26, v8DetectionLoss


class ThermalLoss(SegmentLoss26):
    """Folosim asocierea bazată pe măști doar pe loturile v1."""

    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk, tal_topk2)
        self.detection = v8DetectionLoss(model, tal_topk, tal_topk2)

    def loss(self, preds, batch):
        if "masks" in batch:
            return super().loss(preds, batch)
        # În v2 completăm cu zero cele două componente de segmentare.
        # Rețeaua învață clasa și chenarul, fără ținte artificiale de pixeli.
        detection, _ = self.detection.loss(preds, batch)
        box, cls, dfl = detection.unbind()
        zero = box.new_zeros(())
        values = torch.stack((box, zero, cls, dfl, zero))
        mean = values.detach() / len(batch["img"])
        return values, dict(zip(self.loss_names, mean))


class AlternatingLoader:
    """Parcurge ambele surse o dată pe epocă, inclusiv ultimul lot incomplet."""

    def __init__(self, masks, boxes):
        self.masks, self.boxes = masks, boxes
        self.dataset = torch.utils.data.ConcatDataset([masks.dataset, boxes.dataset])
        self.dataset.labels = masks.dataset.labels + boxes.dataset.labels
        self.sampler = range(len(self.dataset))
        self.batch_size = masks.batch_size
        self.drop_last = False
        self.num_workers = 0

    def __len__(self):
        return len(self.masks) + len(self.boxes)

    def __iter__(self):
        for masks, boxes in zip_longest(self.masks, self.boxes):
            if masks is not None:
                if "masks" not in masks:
                    raise ValueError("Lipsesc măștile v1.")
                yield masks
            if boxes is not None:
                if "masks" in boxes:
                    raise ValueError("Format v2 neașteptat.")
                yield boxes

    def close(self):
        self.masks.close()
        self.boxes.close()


class ThermalTrainer(SegmentationTrainer):
    def get_dataloader(self, dataset_path, batch_size=2, rank=-1, mode="train"):
        masks = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode != "train":
            return masks
        args = copy(self.args)
        args.task = "detect"
        folder = ROOT / "dataset/boxes/images"
        dataset = build_yolo_dataset(args, str(folder), batch_size, self.data, stride=self.stride)
        boxes = build_dataloader(dataset, batch=batch_size, workers=0, shuffle=True, rank=rank)
        print(f"V1: {len(masks.dataset)} imagini cu măști, V2: {len(dataset)} cu chenare", flush=True)
        return AlternatingLoader(masks, boxes)


def install_loss(trainer):
    # YOLO26 are două ramuri la antrenare. Checkpoint-ul final păstrează
    # arhitectura Ultralytics standard, pentru inferență fără acest script.
    trainer.model.criterion = E2ELoss(trainer.model, ThermalLoss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT.parent / "models/yolo26/segment/yolo26n-seg.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Acest script necesită un GPU CUDA.")
    if not args.base.is_file():
        raise FileNotFoundError(args.base)
    print(ultralytics.__version__, torch.__version__, torch.cuda.get_device_name(0))
    model = YOLO(str(args.base.resolve()), task="segment")
    if model.task != "segment" or len(model.names) != 80:
        raise ValueError("Este necesar modelul de bază YOLO26n-seg COCO.")
    model.add_callback("on_train_start", install_loss)
    model.train(
        trainer=ThermalTrainer, data=str(ROOT / "dataset/data.yaml"),
        project=str(ROOT / "runs"), name="yolo_thermal", device=0,
        epochs=args.epochs, patience=8, batch=args.batch, imgsz=640,
        workers=0, amp=False, seed=42, optimizer="AdamW", lr0=0.001,
        nbs=16, warmup_bias_lr=0.001, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
        mosaic=0.0, close_mosaic=0, cache=False, plots=False,
        save=True, val=True, verbose=False,
    )
    best = model.trainer.best
    output = best.parent / "yolo_thermal.pt"
    shutil.copyfile(best, output)
    print(f"Model selectat pe validare: {output}")


if __name__ == "__main__":
    main()
