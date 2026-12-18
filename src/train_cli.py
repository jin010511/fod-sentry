import sys, resource, time
import torch

torch.set_num_threads(3)
from ultralytics import YOLO

imgsz = int(sys.argv[1]); batch = int(sys.argv[2]); epochs = int(sys.argv[3]); name = sys.argv[4]
t0 = time.time()
m = YOLO("yolov8n.pt")
m.train(data="data/ds_drone/data.yaml", epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
        workers=0, amp=False, val=False, plots=False, project="runs", name=name, exist_ok=True,
        verbose=False, seed=0, close_mosaic=1)
print("DONE", name, "secs", round(time.time() - t0, 1),
      "peakRSS", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "MB", flush=True)
