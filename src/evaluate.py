"""Evaluate the exported ONNX detector exactly as the browser runs it.

Computes per-class AP@0.5, mAP@0.5, recall at the app's default threshold, and
recall stratified by measured image luminance (proxy for low-light conditions).
Writes web/metrics.json for the "모델 · 데이터 정보" panel.
"""
import glob
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

SZ = 384
NAMES = ["metal_fastener", "metal_object", "tool", "plastic_debris", "natural"]
CONF = 0.35
IOU_THR = 0.5


def letterbox(img, size=SZ):
    scale = min(size / img.width, size / img.height)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    dx, dy = (size - w) // 2, (size - h) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img.resize((w, h), Image.BILINEAR), (dx, dy))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = a.transpose(2, 0, 1)[None, ...]
    return chw, scale, dx, dy


def load_labels(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 5:
                c, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                out.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def nms(dets, thr=0.45):
    dets = sorted(dets, key=lambda d: -d[4])
    keep = []
    for d in dets:
        ok = True
        for k in keep:
            xx1, yy1 = max(d[0], k[0]), max(d[1], k[1])
            xx2, yy2 = min(d[2], k[2]), min(d[3], k[3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            ua = (d[2] - d[0]) * (d[3] - d[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
            if ua > 0 and inter / ua >= thr:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ap_all_point(recall, precision):
    """All-point interpolated AP (COCO-style)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main(split="test", max_images=600):
    sess = ort.InferenceSession("web/model.onnx", providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    images = sorted(glob.glob(f"data/ds_fod/images/{split}/*.jpg"))[:max_images]
    per_cls = {i: {"scores": [], "matches": [], "npos": 0} for i in range(len(NAMES))}
    bright_recall = {"dark": [0, 0], "normal": [0, 0]}
    tp_total = fp_total = 0
    lum_list = []

    for ip in images:
        img = Image.open(ip).convert("RGB")
        g = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32)
        lum = float(g.mean())
        lum_list.append(lum)
        bucket = "dark" if lum < 55 else "normal"

        chw, scale, dx, dy = letterbox(img)
        out = sess.run(None, {iname: chw})[0]                       # [1, 4+nc, N]
        ch, n = out.shape[1], out.shape[2]
        dets = []
        for i in range(n):
            scores = out[0, 4:, i]
            c = int(np.argmax(scores))
            s = float(scores[c])
            if s < CONF:
                continue
            cx, cy, w, h = out[0, 0, i], out[0, 1, i], out[0, 2, i], out[0, 3, i]
            dets.append([(cx - w / 2 - dx) / scale, (cy - h / 2 - dy) / scale,
                         (cx + w / 2 - dx) / scale, (cy + h / 2 - dy) / scale, s, c])
        dets = nms(dets)

        gts = load_labels(ip.replace("/images/", "/labels/").replace(".jpg", ".txt"))
        gts_xy = []
        W, H = img.width, img.height
        for c, x1, y1, x2, y2 in gts:
            gts_xy.append((c, x1 * W, y1 * H, x2 * W, y2 * H))
            per_cls[c]["npos"] += 1

        used = [False] * len(gts_xy)
        for d in dets:
            cls = d[5]
            best_i, best_v = -1, 0.0
            for gi, gt in enumerate(gts_xy):
                if gt[0] != cls or used[gi]:
                    continue
                v = iou(d[:4], gt[1:])
                if v > best_v:
                    best_v, best_i = v, gi
            hit = best_v >= IOU_THR
            per_cls[cls]["scores"].append(d[4])
            per_cls[cls]["matches"].append(1 if hit else 0)
            if hit:
                used[best_i] = True
                tp_total += 1
            else:
                fp_total += 1

        if gts_xy:
            bright_recall[bucket][1] += 1
            if any(m for d_i, m in enumerate(per_cls[gts_xy[0][0]]["matches"]) if m):
                pass
            hit_any = any(u for u in used)
            bright_recall[bucket][0] += 1 if hit_any else 0

    classes = []
    aps = []
    for c, name in enumerate(NAMES):
        d = per_cls[c]
        if d["scores"]:
            order = np.argsort(-np.array(d["scores"]))
            m = np.array(d["matches"])[order]
            tp = np.cumsum(m)
            fp = np.cumsum(1 - m)
            recall = tp / max(1, d["npos"])
            precision = tp / np.maximum(1, tp + fp)
            ap = ap_all_point(recall, precision)
            rec = float(recall[-1]) if len(recall) else 0.0
        else:
            ap, rec = 0.0, 0.0
        aps.append(ap)
        classes.append({"name": name, "ap50": round(ap, 3), "recall": round(rec, 3),
                        "gt": d["npos"], "det": len(d["scores"])})

    mAP = float(np.mean(aps))
    lum_sorted = sorted(lum_list)
    metrics = {
        "model": f"YOLOv8n fine-tuned · {SZ}px · ONNX · CPU 학습(샌드박스)",
        "split": split,
        "images": len(images),
        "conf_threshold": CONF,
        "iou_threshold": IOU_THR,
        "mAP50": round(mAP, 3),
        "mean_luminance": round(float(np.mean(lum_sorted)) if lum_sorted else 0, 1),
        "dark_image_ratio": round(sum(1 for l in lum_sorted if l < 55) / max(1, len(lum_sorted)), 3),
        "recall_any_dark": round(bright_recall["dark"][0] / max(1, bright_recall["dark"][1]), 3),
        "recall_any_normal": round(bright_recall["normal"][0] / max(1, bright_recall["normal"][1]), 3),
        "classes": classes,
        "summary": "", "limitations": [], "provenance": "",
    }
    json.dump(metrics, open("evidence/metrics_raw.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
