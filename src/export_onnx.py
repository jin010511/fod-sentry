"""Export the trained checkpoint to ONNX (opset 12, fixed 320x320) for browser use."""
import os
import shutil

import torch
from ultralytics.nn.tasks import DetectionModel

CKPT = "runs/fod_loop/ckpt.pt"
OUT = "web/model.onnx"

state = torch.load(CKPT, map_location="cpu", weights_only=False)
model = DetectionModel(cfg=state["cfg"], nc=state["nc"], verbose=False)
model.load_state_dict(state["model"])
model.eval()
model.fuse() if hasattr(model, "fuse") else None

dummy = torch.zeros(1, 3, 384, 384)
torch.onnx.export(
    model, dummy, OUT,
    input_names=["images"], output_names=["output0"],
    opset_version=12, do_constant_folding=True, dynamo=False,
)
size = os.path.getsize(OUT)
print(f"exported {OUT} {size/1e6:.1f} MB from iter={state['iter']}")
# keep a copy of the checkpoint next to the model for provenance
os.makedirs("web/artifacts", exist_ok=True)
shutil.copy(CKPT, "web/artifacts/fod_yolov8n_ckpt.pt")
