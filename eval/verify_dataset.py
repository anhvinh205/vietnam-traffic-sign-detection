"""Independent check of the exported files. Run with python eval/verify_dataset.py."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
DATA = ROOT / "data"
SPLITS = ("train", "val", "test")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def describe(paths):
    src, dst = paths
    data = dst.read_bytes()
    digest = hashlib.md5(data).digest()
    check(digest == hashlib.md5(src.read_bytes()).digest(), f"Source mismatch {dst}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
    check(image is not None, f"Unreadable image {dst}")
    reduced = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype("f"))[:8, :8]
    dh = int(np.packbits(np.diff(reduced.astype(int), axis=1) > 0).tobytes().hex(), 16)
    ph = int(np.packbits(dct > np.median(dct)).tobytes().hex(), 16)
    thumb = cv2.resize(image, (36, 30), interpolation=cv2.INTER_AREA).flatten()
    return digest, image.shape, dh, ph, thumb


def ratio(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x+w, u+r)-max(x, u)) * max(0, min(y+h, v+s)-max(y, v))
    return area / (w*h+r*s-area)


def audit(ds):
    print(f"Checking {ds}...", flush=True)
    base = DATA / "processed" / ds
    is_acad = ds == "academic"
    raw = DATA / "raw" / ds
    if is_acad:
        scenes = {a["file_name"]: a["scene_id"] for a in load_csv(CONFIG / "academic_scene_groups.csv")}
    else:
        raw = raw / "za_traffic_2020" / "traffic_train"
        coco = json.loads((raw / "train_traffic_sign_dataset.json").read_text(encoding="utf8"))
        scenes = {a["file_name"]: a["street_id"] for a in coco["images"]}
    cfg = CONFIG / ("data_academic.yaml" if is_acad else "data_zalo_7cls.yaml")
    spec = yaml.safe_load(cfg.read_text(encoding="utf8"))
    rows = load_csv(base / "split_manifest.csv")
    inventory = load_csv(base / "image_audit.csv")
    check(len(inventory) == len(scenes) and {a["file_name"] for a in inventory} == scenes.keys(), ds)
    included = {a["file_name"] for a in inventory if a["status"] == "kept"}
    check({r["orig_file"] for r in rows} == included and len(rows) == len(included), "Missing or duplicate files")
    check(not included.intersection(r["file_name"] for r in load_csv(CONFIG / f"{ds}_quarantine.csv")),
          "Quarantine leakage")
    owners = defaultdict(set)
    tasks = []
    for r in rows:
        n = r["orig_file"]
        s = r["split"]
        src = raw / (r["orig_split"] if is_acad else "images") / n
        dst = base / spec[s] / r["file_name"]
        tasks.append((src, dst))
        owners[("group", r["group_id"])].add(s)
        owners[("scene", scenes[n])].add(s)
        prefix = re.match(r"IMG_\d+-MOV", n)
        if prefix:
            owners[("clip", prefix.group())].add(s)
    check(all(len(v) == 1 for v in owners.values()), "Group spans multiple splits")
    with ThreadPoolExecutor(5) as pool:
        desc = list(pool.map(describe, tasks))
    digests = {rec[0] for rec in desc}
    check(len(digests) == len(rows), "Repeated image content")
    for r, (_, shape, *_) in zip(rows, desc):
        check(shape == (int(r["height"]), int(r["width"])), r["orig_file"])
    matrix = np.stack([v[-1] for v in desc]).astype("f")
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.maximum(1e-6, np.linalg.norm(matrix, axis=1, keepdims=True))
    indices = {s: [i for i, r in enumerate(rows) if r["split"] == s] for s in SPLITS}
    report = dict(images=len(rows), boxes=0, shared_groups=0, duplicate_files=0, splits={}, cross_split={})
    for a, b in combinations(SPLITS, 2):
        i, j = indices[a], indices[b]
        dist_d = min((desc[x][2] ^ desc[y][2]).bit_count() for x in i for y in j)
        dist_p = min((desc[x][3] ^ desc[y][3]).bit_count() for x in i for y in j)
        sim = float(np.max(matrix[i] @ matrix[j].T))
        check(dist_d > 5 and dist_p > 6 and sim <= (.92 if is_acad else .95), f"Visual overlap {a} {b}")
        report["cross_split"][f"{a}_{b}"] = dict(min_dhash=dist_d, min_phash=dist_p,
                                                  max_correlation=round(sim, 5))
    max_overlap = 0.0
    for s in SPLITS:
        data = json.loads((base / f"annotations_{s}.coco.json").read_text(encoding="utf8"))
        check({c["id"]: c["name"] for c in data["categories"]} == spec["names"], f"Class mapping in {s}")
        by_name = {r["file_name"]: r for r in rows if r["split"] == s}
        check({p.name for p in (base / spec[s]).iterdir()} == by_name.keys(), s)
        check({p.name for p in (base / "labels" / s).iterdir()} ==
              {Path(n).stem+".txt" for n in by_name}, s)
        check({a["file_name"] for a in data["images"]} == by_name.keys(), s)
        boxes = defaultdict(list)
        for a in data["annotations"]:
            boxes[a["image_id"]].append(a)
        freq = Counter()
        for im in data["images"]:
            name = im["file_name"]
            rec = by_name[name]
            w, h = int(rec["width"]), int(rec["height"])
            labels = base / "labels" / s / (Path(name).stem + ".txt")
            lines = labels.read_text(encoding="utf8").splitlines()
            anns = boxes.pop(im["id"])
            check((w, h) == (im["width"], im["height"]), name)
            check(0 < len(anns) == len(lines) == len(set(lines)) == int(rec["num_boxes"]), name)
            for line, ann in zip(lines, anns):
                cls, cx, cy, bw, bh = map(float, line.split())
                check(cls == ann["category_id"] and cls in spec["names"], name)
                freq[int(cls)] += 1
                x, y, width, height = ann["bbox"]
                check(0 <= x < x+width <= w and 0 <= y < y+height <= h, name)
                diff = (x-w*(cx-bw/2), y-h*(cy-bh/2), width-w*bw, height-h*bh)
                check(all(abs(v) < .001 for v in diff), name)
            for left, right in combinations(anns, 2):
                overlap = ratio(left["bbox"], right["bbox"])
                check(overlap < .40, f"Box conflict {name}")
                max_overlap = max(max_overlap, overlap)
        check(not boxes and set(freq) == set(spec["names"]), s)
        report["boxes"] += sum(freq.values())
        report["splits"][s] = dict(images=len(by_name), boxes=sum(freq.values()), classes=len(freq),
                                    groups=len({r["group_id"] for r in by_name.values()}),
                                    min_boxes_per_class=min(freq.values()))
    report["max_box_iou"] = round(max_overlap, 5)
    report["status"] = "passed"
    print(report, flush=True)
    return report, digests


if __name__ == "__main__":
    cv2.setNumThreads(1)
    academic, first = audit("academic")
    zalo, second = audit("zalo2020")
    check(first.isdisjoint(second), "Image shared by datasets")
    report = dict(academic=academic, zalo2020=zalo, cross_dataset_exact_duplicates=0)
    path = ROOT / "outputs" / "figures" / "split_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf8")

