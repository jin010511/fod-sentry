"""Freeze model raw outputs + the Python reference detections for JS parity testing."""
import glob
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

import sys
sys.path.insert(0, "src")
from evaluate import CONF, nms, letterbox  # noqa: E402

sess = ort.InferenceSession("web/model.onnx", providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
ifiles = ["data/ds_fod/images/test/" + n for n in ["003355.jpg","004610.jpg","002732.jpg","002845.jpg","004601.jpg"]]
cases = []
for ip in ifiles:
    img = Image.open(ip).convert("RGB")
    chw, scale, dx, dy = letterbox(img, 384)
    out = sess.run(None, {iname: chw})[0]
    np.save(f"evidence/parity_{ip.split('/')[-1]}.npy", out.astype(np.float32))
    dets = []
    ch, n = out.shape[1], out.shape[2]
    for i in range(n):
        s = out[0, 4:, i]
        c = int(np.argmax(s))
        if float(s[c]) < CONF:
            continue
        cx, cy, w, h = out[0, 0, i], out[0, 1, i], out[0, 2, i], out[0, 3, i]
        dets.append([float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2), float(s[c]), c])
    kept = nms(dets)
    cases.append({
        "file": ip.split("/")[-1],
        "shape": list(out.shape),
        "npy": f"evidence/parity_{ip.split('/')[-1]}.npy",
        "conf": CONF,
        "dets": [[round(v, 4) for v in d[:4]] + [round(d[4], 6), d[5]] for d in kept],
    })

json.dump({"cases": cases}, open("evidence/parity.json", "w"), ensure_ascii=False, indent=1)
print("cases", len(cases), "dets", [len(c["dets"]) for c in cases])
