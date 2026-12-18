"""Error analysis: what happens to the highest-risk class (metal_fastener)?"""
import glob
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, "src")
from evaluate import CONF, IOU_THR, iou, letterbox, load_labels, nms  # noqa: E402

NAMES = ["metal_fastener", "metal_object", "tool", "plastic_debris", "natural"]
sess = ort.InferenceSession("web/model.onnx", providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

by_size = {"tiny(<16px)": [0, 0], "small(16-32px)": [0, 0], "medium(>32px)": [0, 0]}
conf_mat = {c: {n: 0 for n in NAMES} for c in NAMES}
conf_mat["_fp"] = {n: 0 for n in NAMES}
missed = 0
total_gt = 0

for ip in sorted(glob.glob("data/ds_fod/images/test/*.jpg"))[:200]:
    img = Image.open(ip).convert("RGB")
    W, H = img.size
    chw, scale, dx, dy = letterbox(img, 384)
    out = sess.run(None, {iname: chw})[0]
    n = out.shape[2]
    dets = []
    for i in range(n):
        s = out[0, 4:, i]
        c = int(np.argmax(s))
        if float(s[c]) < CONF:
            continue
        cx, cy, w, h = out[0, 0, i], out[0, 1, i], out[0, 2, i], out[0, 3, i]
        dets.append([(cx - w / 2 - dx) / scale, (cy - h / 2 - dy) / scale,
                     (cx + w / 2 - dx) / scale, (cy + h / 2 - dy) / scale, float(s[c]), c])
    dets = nms(dets)
    gts = load_labels(ip.replace("/images/", "/labels/").replace(".jpg", ".txt"))
    g = [(c, x1 * W, y1 * H, x2 * W, y2 * H) for c, x1, y1, x2, y2 in gts]
    total_gt += len(g)
    used = [False] * len(g)
    for d in dets:
        best_i, best_v = -1, 0.0
        for gi, gt in enumerate(g):
            if used[gi]:
                continue
            v = iou(d[:4], gt[1:])
            if v > best_v:
                best_v, best_i = v, gi
        if best_v >= IOU_THR:
            conf_mat[NAMES[g[best_i][0]]][NAMES[d[5]]] += 1
            used[best_i] = True
        else:
            conf_mat["_fp"][NAMES[d[5]]] += 1
    for gi, gt in enumerate(g):
        if used[gi]:
            continue
        missed += 1
        side = min(gt[3] - gt[1], gt[4] - gt[2])
        key = "tiny(<16px)" if side < 16 else "small(16-32px)" if side < 32 else "medium(>32px)"
        by_size[key][0] += 1
        by_size[key][1] += 1

matched = sum(sum(v.values()) for k, v in conf_mat.items() if k != "_fp")
report = {
    "images": 200, "gt_total": total_gt, "matched": matched, "missed": missed,
    "recall_box": round(matched / max(1, total_gt), 3),
    "missed_by_size": {k: v[0] for k, v in by_size.items()},
    "confusion": {k: {n: c for n, c in v.items() if c} for k, v in conf_mat.items() if k != "_fp"},
    "false_positives": conf_mat.get("_fp", {}),
}
json.dump(report, open("evidence/error_analysis.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(report, indent=2, ensure_ascii=False))
