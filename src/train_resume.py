"""Resumable, one-epoch-per-invocation trainer.

The sandbox host is memory-constrained and its OOM killer terminates long
training processes unpredictably, so training is advanced one epoch per call and
resumed from the last checkpoint. Each call appends to a stage counter file.
"""
import os
import sys
import time

import torch

torch.set_num_threads(3)
from ultralytics import YOLO  # noqa: E402

RUN = "modelA"
ROOT = f"runs/detect/{RUN}"
last = f"{ROOT}/weights/last.pt"
stage_file = f"{ROOT}/stage.txt"

stage = int(open(stage_file).read().strip()) if os.path.exists(stage_file) else 0
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 320
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 4

model = YOLO(last) if os.path.exists(last) else YOLO("yolov8n.pt")
lr0 = 0.01 if stage == 0 else 0.0035
mosaic = 0.8 if stage < 6 else 0.2
t0 = time.time()
model.train(
    data="data/ds_drone/data.yaml", epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
    workers=0, amp=False, val=False, plots=False, project="runs/detect", name=RUN,
    exist_ok=True, verbose=False, seed=0, lr0=lr0, lrf=0.1, warmup_epochs=0.3,
    mosaic=mosaic, close_mosaic=0, save=True, deterministic=True,
)
os.makedirs(ROOT, exist_ok=True)
open(stage_file, "w").write(str(stage + epochs))
print(f"STAGE_OK {stage}->{stage + epochs} secs {time.time() - t0:.0f}", flush=True)
