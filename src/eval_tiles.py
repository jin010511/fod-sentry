"""Tiled ("정밀 모드") inference evaluation.

Small FOD (bolts, washers, wire) occupy a handful of pixels at 384px full-frame
input. This runs the same model on overlapping 2x2 tiles, so each small object
is seen at ~2x resolution, then merges detections with global NMS. The measured
delta is reported in docs/05-실험-결과.md and drives the app's 정밀 모드 toggle.
"""
import glob
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, "src")
from evaluate import SZ, CONF, IOU_THR, ap_all_point, iou, letterbox, load_labels, nms  # noqa: E402

NAMES = ["metal_fastener", "metal_object", "tool", "plastic_debris", "natural"]
TILES = 2
OVERLAP = 0.15


def infer(sess, iname, chw):
    return sess.run(None, {iname: chw})[0]


def dets_from_out(out, conf, scale, dx, dy, ox=0.0, oy=0.0):
    ch, n = out.shape[1], out.shape[2]
    out_dets = []
    for i in range(n):
        scores = out[0, 4:, i]
        c = int(np.argmax(scores))
        s = float(scores[c])
        if s < conf:
            continue
        cx, cy, w, h = out[0, 0, i], out[0, 1, i], out[0, 2, i], out[0, 3, i]
        out_dets.append([(cx - w / 2 - dx) / scale + ox, (cy - h / 2 - dy) / scale + oy,
                         (cx + w / 2 - dx) / scale + ox, (cy + h / 2 - dy) / scale + oy, s, c])
    return out_dets


def predict(sess, iname, img, conf, tiled):
    W, H = img.size
    all_dets = []
    if not tiled:
        chw, scale, dx, dy = letterbox(img, SZ)
        return nms(dets_from_out(infer(sess, iname, chw), conf, scale, dx, dy))
    tw, th = W / TILES, H / TILES
    for ty in range(TILES):
        for tx in range(TILES):
            x1 = max(0, int(tx * tw - tw * OVERLAP))
            y1 = max(0, int(ty * th - th * OVERLAP))
            x2 = min(W, int((tx + 1) * tw + tw * OVERLAP))
            y2 = min(H, int((ty + 1) * th + th * OVERLAP))
            crop = img.crop((x1, y1, x2, y2))
            chw, scale, dx, dy = letterbox(crop, SZ)
            all_dets.extend(dets_from_out(infer(sess, iname, chw), conf, scale, dx, dy, x1, y1))
    return nms(all_dets)


def run(tiled, max_images=300):
    sess = ort.InferenceSession("web/model.onnx", providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    images = sorted(glob.glob("data/ds_fod/images/test/*.jpg"))[:max_images]
    per = {i: {"scores": [], "matches": [], "npos": 0} for i in range(5)}
    hits = 0
    for ip in images:
        img = Image.open(ip).convert("RGB")
        dets = predict(sess, iname, img, CONF, tiled)
        gts = load_labels(ip.replace("/images/", "/labels/").replace(".jpg", ".txt"))
        W, H = img.size
        g = [(c, x1 * W, y1 * H, x2 * W, y2 * H) for c, x1, y1, x2, y2 in gts]
        for c, *_ in g:
            per[c]["npos"] += 1
        used = [False] * len(g)
        for d in dets:
            cls = d[5]
            best_i, best_v = -1, 0.0
            for gi, gt in enumerate(g):
                if gt[0] != cls or used[gi]:
                    continue
                v = iou(d[:4], gt[1:])
                if v > best_v:
                    best_v, best_i = v, gi
            hit = best_v >= IOU_THR
            per[cls]["scores"].append(d[4])
            per[cls]["matches"].append(1 if hit else 0)
            if hit:
                used[best_i] = True
        if any(used):
            hits += 1
    out = {"tiled": tiled, "images": len(images), "recall_any": round(hits / len(images), 3), "classes": []}
    aps = []
    for c, name in enumerate(NAMES):
        d = per[c]
        if d["scores"]:
            order = np.argsort(-np.array(d["scores"]))
            m = np.array(d["matches"])[order]
            tp, fp = np.cumsum(m), np.cumsum(1 - m)
            ap = ap_all_point(tp / max(1, d["npos"]), tp / np.maximum(1, tp + fp))
            rec = float(tp[-1] / max(1, d["npos"]))
        else:
            ap, rec = 0.0, 0.0
        aps.append(ap)
        out["classes"].append({"name": name, "ap50": round(ap, 3), "recall": round(rec, 3), "gt": d["npos"]})
    out["mAP50"] = round(float(np.mean(aps)), 3)
    return out


if __name__ == "__main__":
    res = run(tiled=sys.argv[1] == "tiled" if len(sys.argv) > 1 else True)
    json.dump(res, open(f"evidence/tiles_{'tiled' if res['tiled'] else 'full'}.json", "w"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
