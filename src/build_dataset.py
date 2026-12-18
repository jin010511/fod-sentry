"""Build a curated YOLO dataset from FOD-A (Pascal VOC).

Curation decisions (documented for the submission):
1. 31 fine-grained FOD-A categories are merged into 5 risk groups so that the
   service output maps to maintenance action instead of object identity.
2. Near-duplicate video frames are removed with a 64-bit difference hash
   (Hamming <= 3), because FOD-A frames come from ~60fps videos.
3. Class balance is capped per group.
4. The official test split (ImageSets/Main/test.txt) is kept untouched for
   honest evaluation.
"""
import glob
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = "foda/FODPascalVOCFormat-V.2.1/VOC2007"
OUT = "ds_fod"
GROUPS = {
    "metal_fastener": ["Bolt", "Nut", "Washer", "Screw", "Nail", "Wire", "BoltWasher", "BoltNutSet"],
    "metal_object": ["MetalPart", "MetalSheet", "ClampPart", "AdjustableClamp", "FuelCap"],
    "tool": ["Pliers", "Wrench", "AdjustableWrench", "Cutter", "Screwdriver", "Hammer"],
    "plastic_debris": ["PlasticPart", "SodaCan", "Label", "LuggageTag", "Pen", "Tape", "Hose", "LuggagePart", "Battery"],
    "natural": ["Rock", "Wood", "PaintChip"],
}
NAME2GROUP = {n: g for g, ns in GROUPS.items() for n in ns}
CLS = list(GROUPS)  # index order = yolo class id

random.seed(42)


def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def boxes_of(xml_path):
    r = ET.parse(xml_path).getroot()
    out = []
    for o in r.findall("object"):
        name = o.find("name").text
        g = NAME2GROUP.get(name)
        if g is None:
            continue
        b = o.find("bndbox")
        x1, y1 = float(b.find("xmin").text), float(b.find("ymin").text)
        x2, y2 = float(b.find("xmax").text), float(b.find("ymax").text)
        out.append((CLS.index(g), x1, y1, x2, y2))
    return out


def load_ids(split):
    with open(f"{ROOT}/ImageSets/Main/{split}.txt") as f:
        return [l.strip() for l in f if l.strip()]


trainval = load_ids("trainval")
test_ids = load_ids("test")
random.shuffle(trainval)

# --- dedupe + class balance over the trainval pool -------------------------
kept = []
hashes = []
per_group = Counter()
CAP = 700            # images added per dominant group
MAX_IMAGES = 3000
scanned = 0
for pid in trainval:
    img = f"{ROOT}/JPEGImages/{pid}.jpg"
    xml = f"{ROOT}/Annotations/{pid}.xml"
    if not (os.path.exists(img) and os.path.exists(xml)):
        continue
    bs = boxes_of(xml)
    if not bs:
        continue
    scanned += 1
    h = dhash(img)
    if any(hamming(h, k) <= 3 for k in hashes[-400:]):
        continue
    dom = CLS[Counter(b[0] for b in bs).most_common(1)[0][0]]
    if per_group[dom] >= CAP:
        continue
    kept.append((pid, bs))
    hashes.append(h)
    per_group[dom] += 1
    if len(kept) >= MAX_IMAGES:
        break

# --- split kept into train/val --------------------------------------------
random.shuffle(kept)
n_val = max(200, int(len(kept) * 0.15))
val = kept[:n_val]
train = kept[n_val:]

# --- test sample (official test split, untouched images) ------------------
test_kept = []
for pid in test_ids[:600]:
    img = f"{ROOT}/JPEGImages/{pid}.jpg"
    xml = f"{ROOT}/Annotations/{pid}.xml"
    if os.path.exists(img) and os.path.exists(xml):
        bs = boxes_of(xml)
        if bs:
            test_kept.append((pid, bs))

for sub in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)


def write_split(items, split):
    for pid, bs in items:
        src = f"{ROOT}/JPEGImages/{pid}.jpg"
        dst = f"{OUT}/images/{split}/{pid}.jpg"
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
        lines = []
        for c, x1, y1, x2, y2 in bs:
            cx, cy = (x1 + x2) / 2 / 300, (y1 + y2) / 2 / 300
            w, h = (x2 - x1) / 300, (y2 - y1) / 300
            if w <= 0 or h <= 0:
                continue
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        with open(f"{OUT}/labels/{split}/{pid}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))


write_split(train, "train")
write_split(val, "val")
write_split(test_kept, "test")

with open(f"{OUT}/data.yaml", "w") as f:
    f.write(f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
    for i, c in enumerate(CLS):
        f.write(f"  {i}: {c}\n")

stats = {
    "source_images_total": len(trainval) + len(test_ids),
    "trainval_pool": len(trainval),
    "scanned_with_boxes": scanned,
    "kept_after_dedupe_and_cap": len(kept),
    "train": len(train),
    "val": len(val),
    "test": len(test_kept),
    "per_group_train_dominant": dict(per_group),
    "boxes_train": sum(len(b) for _, b in train),
    "boxes_val": sum(len(b) for _, b in val),
    "boxes_test": sum(len(b) for _, b in test_kept),
}
print(json.dumps(stats, indent=2, ensure_ascii=False))
json.dump(stats, open("curation_stats.json", "w"), indent=2, ensure_ascii=False)
