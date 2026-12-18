import sys, resource, time, os
import torch

torch.set_num_threads(3)
from ultralytics import YOLO

stage = int(sys.argv[1])
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
name = "modelA"
prev = f"runs/detect/{name}/weights/last.pt"

if stage == 0 or not os.path.exists(prev):
    model = YOLO("yolov8n.pt")
    lr0 = 0.01
else:
    model = YOLO(prev)
    lr0 = 0.004

mosaic = 0.8 if stage < 4 else 0.3
t0 = time.time()
model.train(
    data="data/ds_drone/data.yaml", epochs=epochs, imgsz=384, batch=4, device="cpu",
    workers=0, amp=False, val=False, plots=False, project="runs", name=name, exist_ok=True,
    verbose=False, seed=0, lr0=lr0, lrf=0.05, warmup_epochs=0.5, mosaic=mosaic,
    close_mosaic=0, save=True,
)
print("STAGE", stage, "done secs", round(time.time() - t0, 1),
      "peakRSS", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "MB", flush=True)
