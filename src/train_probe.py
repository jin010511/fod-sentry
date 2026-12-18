import os, sys, time, threading
import torch

torch.set_num_threads(3)


def rss_mb():
    return int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e6


def monitor():
    while True:
        print(f"RSS {rss_mb():.0f}MB", flush=True)
        time.sleep(10)


threading.Thread(target=monitor, daemon=True).start()

from ultralytics import YOLO  # noqa: E402

imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 320
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 8
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
name = sys.argv[4] if len(sys.argv) > 4 else "probe"

t0 = time.time()
m = YOLO("yolov8n.pt")
m.train(
    data="data/ds_drone/data.yaml", epochs=epochs, imgsz=imgsz, batch=batch, device="cpu",
    workers=0, amp=False, val=False, plots=False, project="runs", name=name, exist_ok=True,
    verbose=False, seed=0, close_mosaic=1,
)
print("DONE", name, "secs", round(time.time() - t0, 1), "rss", round(rss_mb()))
