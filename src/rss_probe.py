import sys, threading, time
import torch

torch.set_num_threads(3)
from ultralytics import YOLO

stop = False


def rss():
    return int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e6


def mon(path):
    with open(path, "w") as f:
        while not stop:
            f.write(f"{time.time():.0f} {rss():.0f}\n")
            f.flush()
            time.sleep(5)


threading.Thread(target=mon, args=("evidence/rss.log",), daemon=True).start()
m = YOLO(sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt")
m.train(data="data/ds_drone/data.yaml", epochs=1, imgsz=384, batch=4, device="cpu", workers=0,
        amp=False, val=False, plots=False, project="runs", name="rssprobe", exist_ok=True,
        verbose=False, seed=0)
stop = True
time.sleep(0.2)
print("final rss", rss())
