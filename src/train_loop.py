"""Crash-tolerant YOLOv8n fine-tuning for the FOD task.

Why a custom loop: the sandbox host kills heavy processes unpredictably at
random points (SIGKILL), and the stock trainer only checkpoints at epoch end,
so nothing survives. This loop checkpoints every SAVE_EVERY iterations and is
driven by an external iteration budget, so every call makes durable progress.

Usage: python src/train_loop.py <iters_this_call> [imgsz] [batch] [lr]
"""
import math
import os
import sys
import time

import torch

torch.set_num_threads(3)

from ultralytics.data.build import build_dataloader, build_yolo_dataset  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG, YAML  # noqa: E402
from ultralytics.cfg import get_cfg as _get_cfg  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
IMGSZ = int(sys.argv[2]) if len(sys.argv) > 2 else 320
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 8
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
TOTAL = int(os.environ.get("TOTAL_ITERS", "2400"))
OUT = "runs/fod_loop"
CKPT = f"{OUT}/ckpt.pt"
os.makedirs(OUT, exist_ok=True)

_hyp_cfg = _get_cfg(overrides={"data": "data/ds_fod/data.yaml", "imgsz": 320, "task": "detect", "mode": "train"})
for k, v in {
    "imgsz": IMGSZ, "rect": False, "cache": False, "single_cls": False, "classes": None,
    "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0, "degrees": 0.0, "shear": 0.0,
    "perspective": 0.0, "flipud": 0.0, "fliplr": 0.5, "hsv_h": 0.015, "hsv_s": 0.7,
    "hsv_v": 0.4, "scale": 0.4, "translate": 0.1, "erasing": 0.0, "auto_augment": None,
}.items():
    setattr(_hyp_cfg, k, v)
hyp = _hyp_cfg

cfg = get_cfg(overrides={"data": "data/ds_fod/data.yaml", "imgsz": IMGSZ,
                         "task": "detect", "mode": "train", "batch": BATCH})
data_dict = YAML.load("data/ds_fod/data.yaml")
data_dict["channels"] = 3
ds = build_yolo_dataset(cfg, "data/ds_fod/images/train", BATCH, data_dict,
                        mode="train", rect=False, stride=32)
loader = build_dataloader(ds, batch=BATCH, workers=0, shuffle=True, rank=-1,
                          drop_last=True, pin_memory=False, device=torch.device("cpu"))

if os.path.exists(CKPT):
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = DetectionModel(cfg=state["cfg"], nc=state["nc"], verbose=False)
    model.load_state_dict(state["model"])
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.937, nesterov=True, weight_decay=5e-4)
    opt.load_state_dict(state["opt"])
    start = state["iter"]
    seen_steps = state["steps"]
    print(f"RESUME iter={start}", flush=True)
else:
    from ultralytics import YOLO
    base_sd = YOLO("yolov8n.pt").model.state_dict()
    model = DetectionModel(cfg="yolov8n.yaml", nc=5, verbose=False)
    sd = model.state_dict()
    transferred = 0
    for k, v in sd.items():
        if k in base_sd and base_sd[k].shape == v.shape:
            sd[k] = base_sd[k]
            transferred += 1
    model.load_state_dict(sd)
    print(f"COCO weights transferred: {transferred}/{len(sd)} tensors", flush=True)
    model.args = hyp
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.937, nesterov=True, weight_decay=5e-4)
    start = 0
    seen_steps = 0

model.train()
model.args = hyp
end = min(start + ITERS, TOTAL)
it = start
t0 = time.time()
while it < end:
    for batch in loader:
        if it >= end:
            break
        lr = LR * 0.5 * (1 + math.cos(math.pi * min(it / TOTAL, 1.0)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch["img"] = batch["img"].float() / 255.0
        loss, _ = model.loss(batch)
        loss = loss.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        it += 1
        seen_steps += 1
        if it % 40 == 0 or it >= end:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "iter": it, "steps": seen_steps, "cfg": model.yaml, "nc": 5}, CKPT)
        if it % 100 == 0:
            print(f"iter {it}/{TOTAL} loss {float(loss):.3f} lr {lr:.4f} "
                  f"{(time.time() - t0) / max(1, it - start):.3f}s/it", flush=True)

torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
            "iter": it, "steps": seen_steps, "cfg": model.yaml, "nc": 5}, CKPT)
print(f"CHUNK_OK iter={it} total={TOTAL} secs={time.time() - t0:.0f}", flush=True)
