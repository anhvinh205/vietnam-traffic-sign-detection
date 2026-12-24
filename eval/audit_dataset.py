"""Rebuild both grouped splits from immutable raw data and reviewed CSVs.

Run python eval/audit_dataset.py from the repository root. Both datasets must
pass validation before publication. Prior exports are archived in data/backups.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW_ACAD = ROOT / "data" / "raw" / "academic"
RAW_ZALO = ROOT / "data" / "raw" / "zalo2020" / "za_traffic_2020" / "traffic_train"
OUTPUT = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
DHASH_MAX_DIST = 5


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def extract_video_prefix(file_name: str) -> str | None:
    """Extracts video sequence prefix from Roboflow-exported filenames.

    Examples:
        IMG_4065-MOV_out0019_png.rf.xxx.jpg -> IMG_4065-MOV
        VID_20231012_123456_frame_001.rf.xxx.jpg -> VID_20231012_123456
    """
    stem = file_name.split(".rf.")[0]
    m = re.match(r"^(IMG_\d+-MOV)_out\d+", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"^([A-Za-z0-9_-]+?)_(?:out|frame)\d+", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def coco_size_bin(w: float, h: float) -> str:
    area = w * h
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"


CONFIG = ROOT / "configs"
SPLITS = tuple(SPLIT_RATIOS)
PHASH_MAX_DIST = 6
MIN_CORR = {"academic": 0.92, "zalo2020": 0.95}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_records(ds, nc):
    academic = ds == "academic"
    sources = {s: RAW_ACAD / s / "_annotations.coco.json" for s in ("train", "valid", "test")} \
        if academic else {"train": RAW_ZALO / "train_traffic_sign_dataset.json"}
    scenes = {r["file_name"]: r["scene_id"] for r in read_csv(CONFIG / "academic_scene_groups.csv")} if academic else {}
    edits = read_csv(CONFIG / f"{ds}_label_fixes.csv")
    fixes = {(r["orig_split"], int(r["ann_id"])): r for r in edits}
    require(len(fixes) == len(edits), "Repeated label edit")
    records = {}
    counts = Counter()
    for sp, path in sources.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {im["id"]: im["file_name"] for im in data["images"]}
        require(len(names) == len(data["images"]), f"Repeated image ID in {path}")
        for im in data["images"]:
            name = im["file_name"]
            require(Path(name).name == name and name not in records, f"Invalid image name {name}")
            scene = scenes[name] if academic else f"street_{int(im['street_id']):02d}"
            records[name] = dict(
                orig_split=sp, src_path=(path.parent if academic else path.parent / "images") / name,
                unique_name=f"{sp}__{name}" if academic else name, scene=scene,
                width=im["width"], height=im["height"], boxes=[],
            )
        for ann in data["annotations"]:
            name = names[ann["image_id"]]
            cid = ann["category_id"]
            counts["raw_boxes"] += 1
            edit = fixes.pop((sp, ann["id"]), None)
            if edit:
                require(edit["file_name"] == name and int(edit["orig_raw_cat_id"]) == cid, f"Stale edit {edit}")
                if edit["action"] == "drop":
                    counts["boxes_dropped"] += 1
                    continue
                require(edit["action"] == "relabel", f"Invalid action {edit}")
                cid = int(edit["new_raw_cat_id"])
                counts["relabeled"] += 1
            require(1 <= cid <= nc, f"Out-of-scope raw class {cid} on {name}")
            records[name]["boxes"].append(dict(yolo_cls=cid-1, bbox=ann["bbox"], source=f"{sp}/{ann['id']}"))
    require(not fixes, f"Unapplied edits {list(fixes)}")
    counts["fixes_applied"] = len(edits)
    counts["raw_images"] = len(records)
    if academic:
        require(records.keys() == scenes.keys(), "Scene table differs from raw inventory")
        for idx, row in enumerate(read_csv(CONFIG / "academic_additions.csv"), 1):
            rec = records[row["file_name"]]
            cid = int(row["raw_cat_id"])
            require(rec["orig_split"] == row["orig_split"] and 1 <= cid <= nc, f"Invalid addition {row}")
            bbox = [float(row[k]) for k in ("x", "y", "w", "h")]
            rec["boxes"].append(dict(yolo_cls=cid-1, bbox=bbox, source=f"added/{idx}"))
            counts["added"] += 1
    return dict(sorted(records.items())), counts


def fingerprint(rec):
    content = rec["src_path"].read_bytes()
    encoded = np.frombuffer(content, dtype=np.uint8)
    img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    require(img is not None and img.shape[:2] == (rec["height"], rec["width"]), f"Bad image {rec['src_path']}")
    rec["md5"] = hashlib.md5(content).hexdigest()
    rec["pixels"] = hashlib.sha256(img).hexdigest()
    gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    rec["dh"] = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]), "big")
    rec["ph"] = int.from_bytes(np.packbits(low > np.median(low)), "big")
    return cv2.resize(gray, (36, 30), interpolation=cv2.INTER_AREA).ravel()


def mark_groups(ds, records, counts):
    """Link scenes before exclusions, so even removed frames can connect two clips."""
    names = list(records)
    n = len(names)
    groups, copies = UnionFind(n), UnionFind(n)
    seen = {}
    indices = {name: i for i, name in enumerate(names)}
    with ThreadPoolExecutor(5) as pool:
        matrix = np.array(list(pool.map(fingerprint, records.values())), dtype=np.float32)
    for i, (name, rec) in enumerate(records.items()):
        for field in ("md5", "pixels", "scene"):
            key = (field, rec[field])
            if key in seen:
                groups.union(seen[key], i)
                if field != "scene":
                    copies.union(seen[key], i)
                    counts[field + "_duplicates"] += 1
            seen.setdefault(key, i)
        prefix = extract_video_prefix(name)
        if prefix:
            groups.union(seen.setdefault(("clip", prefix), i), i)
            counts["video_prefix_imgs"] += 1
    for row in read_csv(CONFIG / "reviewed_image_pairs.csv"):
        if row["dataset"] != ds:
            continue
        a, b = row["keep"], row["duplicate"]
        # Only explicitly reviewed re-encodings may be removed by similarity.
        ims = [cv2.imdecode(np.frombuffer(records[k]["src_path"].read_bytes(), np.uint8),
                            cv2.IMREAD_COLOR) for k in (a, b)]
        require(cv2.PSNR(*ims) > 33, f"Unexpected change in reviewed pair {a} / {b}")
        copies.union(indices[a], indices[b])
        groups.union(indices[a], indices[b])
    matrix -= matrix.mean(axis=1, keepdims=True)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-6)
    corr = matrix @ matrix.T
    for i, j in zip(*np.where(np.tril(corr, -1) > MIN_CORR[ds])):
        groups.union(int(i), int(j))
    hashes = [(r["dh"], r["ph"]) for r in records.values()]
    for i, (d, p) in enumerate(hashes):
        for j in range(i):
            d2, p2 = hashes[j]
            if (d ^ d2).bit_count() <= DHASH_MAX_DIST or (p ^ p2).bit_count() <= PHASH_MAX_DIST:
                groups.union(i, j)
    by_copy = defaultdict(list)
    group_ids = {}
    for i, name in enumerate(names):
        rec = records[name]
        key = groups.find(i)
        rec["group_id"] = group_ids.setdefault(key, f"grp_{i:04d}" if ds == "academic" else rec["scene"])
        by_copy[names[copies.find(i)]].append(name)
    counts["exact_md5_removed"] = counts.pop("md5_duplicates", 0)
    counts["other_copies_removed"] = n - len(by_copy) - counts["exact_md5_removed"]
    return by_copy


def iou(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    overlap = max(0, min(x+w, xx+ww)-max(x, xx)) * max(0, min(y+h, yy+hh)-max(y, yy))
    return overlap / (w*h + ww*hh - overlap)


def merge_boxes(boxes, name, log):
    """Observed same-object IoUs start at 0.428 after manual review of crowded signs."""
    uf = UnionFind(len(boxes))
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            if iou(a["bbox"], b["bbox"]) >= 0.40:
                require(a["yolo_cls"] == b["yolo_cls"], f"Label conflict {name} {a} {b}")
                uf.union(j, i)
    clusters = defaultdict(list)
    for i, box in enumerate(boxes):
        clusters[uf.find(i)].append(box)
    results = []
    for cluster in clusters.values():
        bbox = cluster[0]["bbox"]
        if len(cluster) > 1:
            bbox = np.median([b["bbox"] for b in cluster], axis=0).tolist()
            require(all(iou(bbox, b["bbox"]) >= 0.40 for b in cluster), f"Ambiguous cluster {name}")
            log.append(dict(file_name=name, yolo_cls=cluster[0]["yolo_cls"], bbox=json.dumps(bbox),
                            sources=" ".join(b["source"] for b in cluster)))
        results.append(dict(yolo_cls=cluster[0]["yolo_cls"], bbox=bbox))
    return results


def clean(ds, records, counts):
    copies = mark_groups(ds, records, counts)
    quarantine = {r["file_name"]: r["reason"] for r in read_csv(CONFIG / f"{ds}_quarantine.csv")}
    require(quarantine.keys() <= records.keys(), "Unknown file in quarantine list")
    groups, dispositions, log = defaultdict(list), [], []
    for name, aliases in copies.items():
        rec = records[name]
        boxes = [b for alias in aliases for b in records[alias]["boxes"]]
        reason = next((quarantine[a] for a in aliases if a in quarantine), "")
        if reason:
            status = "quarantine"
            counts["quarantined_images"] += 1
            counts["quarantined_boxes"] += len(boxes)
        elif not boxes:
            status = "empty"
            counts["empty_dropped"] += 1
        else:
            status = "kept"
            rec["boxes"] = merge_boxes(boxes, name, log)
            counts["merged_boxes_removed"] += len(boxes) - len(rec["boxes"])
            groups[rec["group_id"]].append(rec)
        for alias in aliases:
            dispositions.append(dict(file_name=alias, representative=name, scene=records[alias]["scene"],
                                     group_id=rec["group_id"], status=status if alias == name else "duplicate",
                                     reason=reason))
    counts["num_groups"] = len(groups)
    return groups, dispositions, log


def split_groups(groups, nc):
    """Minimize weighted absolute deviations using one binary decision per group and split."""
    rows = []
    for group in groups.values():
        boxes = [b for r in group for b in r["boxes"]]
        sizes = Counter(coco_size_bin(*b["bbox"][2:]) for b in boxes)
        labels = Counter(b["yolo_cls"] for b in boxes)
        rows.append([len(group), len(boxes), sizes["small"], sizes["medium"], sizes["large"],
                     *[labels[i] for i in range(nc)]])
    features = np.array(rows, dtype=float).T
    totals = features.sum(axis=1)
    n = len(groups)
    m = len(totals)
    design = np.kron(np.eye(3), features)
    target = np.kron(list(SPLIT_RATIOS.values()), totals)
    weights = np.array([65, 26, 3, 3, 1] + [1]*nc) / np.maximum(1, totals)
    cost = np.r_[np.zeros(3*n), np.tile(weights, 3)]
    # Three splits, each with n assignment variables and m absolute deviations.
    identity = np.eye(3*m)
    equality = np.hstack([np.eye(n)]*3 + [np.zeros((n, 3*m))])
    actual = np.hstack([design, np.zeros_like(identity)])
    delta = np.tile(totals * np.array([0.009, 0.025] + [1.]*(m-2)), 3)
    minimum = np.maximum(target - delta, np.tile([0]*5 + [1]*nc, 3))
    constraints = [
        LinearConstraint(csr_matrix(equality), 1, 1),
        LinearConstraint(csr_matrix(actual), minimum, target + delta),
        LinearConstraint(csr_matrix(np.hstack([design, -identity])), ub=target),
        LinearConstraint(csr_matrix(np.hstack([design, identity])), lb=target),
    ]
    result = milp(cost, integrality=np.r_[np.ones(3*n), np.zeros(3*m)],
                  bounds=Bounds(0, np.r_[np.ones(3*n), np.full(3*m, np.inf)]),
                  constraints=constraints, options={"node_limit": 300, "mip_rel_gap": 0.025})
    require(result.x is not None, f"No feasible whole-group split: {result.message}")
    choices = result.x[:3*n].reshape(3, n).argmax(axis=0)
    split = {s: [] for s in SPLITS}
    for idx, group in zip(choices, groups.values()):
        split[SPLITS[idx]].extend(group)
    return split


def prepare_clean_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    for sp in SPLIT_RATIOS:
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)


def write_yolo_and_coco(
    out_dir: Path,
    split_records: dict[str, list[dict]],
    categories: list[dict],
    dataset_tag: str,
) -> dict:
    prepare_clean_dir(out_dir)
    manifest_rows = []
    stats = {"dataset": dataset_tag, "splits": {}}

    for sp, recs in split_records.items():
        coco_imgs = []
        coco_anns = []
        ann_id = 1
        class_counts = Counter()
        size_counts = Counter()
        tiny_under_6px = 0

        for img_idx, rec in enumerate(recs, start=1):
            src = rec["src_path"]
            # Prefix with orig_split to avoid any hypothetical filename collisions
            dst_name = f"{rec['unique_name']}"
            dst_img = out_dir / "images" / sp / dst_name
            shutil.copy2(src, dst_img)

            w_img, h_img = rec["width"], rec["height"]
            coco_imgs.append(
                {
                    "id": img_idx,
                    "file_name": dst_name,
                    "width": w_img,
                    "height": h_img,
                    "group_id": rec["group_id"],
                }
            )

            label_path = out_dir / "labels" / sp / (Path(dst_name).stem + ".txt")
            yolo_lines = []
            for box in rec["boxes"]:
                cls_id = box["yolo_cls"]
                x, y, bw, bh = box["bbox"]
                x1, y1, cw, ch = x, y, bw, bh
                require(0 <= x < x+bw <= w_img and 0 <= y < y+bh <= h_img, f"Invalid bbox {dst_name}")
                xc = (x1 + cw / 2.0) / w_img
                yc = (y1 + ch / 2.0) / h_img
                wn = cw / w_img
                hn = ch / h_img
                yolo_lines.append(f"{cls_id} {xc:.9f} {yc:.9f} {wn:.9f} {hn:.9f}")

                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": cls_id,
                        "bbox": [x1, y1, cw, ch],
                        "area": round(cw * ch, 2),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                ann_id += 1
                class_counts[cls_id] += 1
                size_counts[coco_size_bin(cw, ch)] += 1
                if min(cw, ch) < 6.0:
                    tiny_under_6px += 1

            label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            manifest_rows.append(
                {
                    "split": sp,
                    "file_name": dst_name,
                    "orig_split": rec["orig_split"],
                    "orig_file": src.name,
                    "group_id": rec["group_id"],
                    "width": w_img,
                    "height": h_img,
                    "num_boxes": len(yolo_lines),
                }
            )

        coco_out = {
            "info": {"description": f"{dataset_tag} grouped split ({sp})"},
            "images": coco_imgs,
            "annotations": coco_anns,
            "categories": categories,
        }
        (out_dir / f"annotations_{sp}.coco.json").write_text(
            json.dumps(coco_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        total_boxes = sum(class_counts.values())
        stats["splits"][sp] = {
            "images": len(recs),
            "boxes": total_boxes,
            "size_counts": dict(size_counts),
            "size_pct": {k: round(size_counts[k] / max(1, total_boxes) * 100.0, 2) for k in ("small", "medium", "large")},
            "tiny_under_6px": tiny_under_6px,
            "class_counts": {int(k): int(v) for k, v in sorted(class_counts.items())},
        }

    manifest_path = out_dir / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "file_name", "orig_split", "orig_file", "group_id", "width", "height", "num_boxes"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return stats


def plot_academic_eda(stats: dict, class_names: dict[int, str], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.8, 1.0]})

    # Panel 1: Class counts across train/val/test
    cids = sorted(class_names)
    labels = [f"{cid}: {class_names[cid].split('_')[0]}" for cid in cids]
    x = np.arange(len(cids))
    tr = np.array([stats["splits"]["train"]["class_counts"].get(c, 0) for c in cids])
    va = np.array([stats["splits"]["val"]["class_counts"].get(c, 0) for c in cids])
    te = np.array([stats["splits"]["test"]["class_counts"].get(c, 0) for c in cids])
    axes[0].bar(x, tr, label="train", color="#2563eb")
    axes[0].bar(x, va, bottom=tr, label="val", color="#f59e0b")
    axes[0].bar(x, te, bottom=tr + va, label="test", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Number of boxes")
    axes[0].set_title("Academic 23-Class Distribution (Grouped Split)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: COCO bbox size % across splits
    splits = ["train", "val", "test"]
    sx = np.arange(len(splits))
    sm = [stats["splits"][s]["size_pct"]["small"] for s in splits]
    md = [stats["splits"][s]["size_pct"]["medium"] for s in splits]
    lg = [stats["splits"][s]["size_pct"]["large"] for s in splits]
    w = 0.26
    axes[1].bar(sx - w, sm, width=w, label="small (<32²)", color="#ef4444")
    axes[1].bar(sx, md, width=w, label="medium (32²–96²)", color="#3b82f6")
    axes[1].bar(sx + w, lg, width=w, label="large (≥96²)", color="#22c55e")
    for i, s in enumerate(splits):
        axes[1].text(i - w, sm[i] + 1.0, f"{sm[i]:.1f}%", ha="center", fontsize=8)
        axes[1].text(i, md[i] + 1.0, f"{md[i]:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + w, lg[i] + 1.0, f"{lg[i]:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(splits)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Percentage of boxes (%)")
    axes[1].set_title("COCO Box Size Balance (Post Re-split)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = fig_dir / "academic_audit_eda.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved EDA plot: {out}")


def plot_zalo_eda(stats: dict, class_names: dict[int, str], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.5, 1.0]})

    cids = sorted(class_names)
    labels = [f"{cid}: {class_names[cid]}" for cid in cids]
    x = np.arange(len(cids))
    tr = np.array([stats["splits"]["train"]["class_counts"].get(c, 0) for c in cids])
    va = np.array([stats["splits"]["val"]["class_counts"].get(c, 0) for c in cids])
    te = np.array([stats["splits"]["test"]["class_counts"].get(c, 0) for c in cids])
    axes[0].bar(x, tr, label="train", color="#2563eb")
    axes[0].bar(x, va, bottom=tr, label="val", color="#f59e0b")
    axes[0].bar(x, te, bottom=tr + va, label="test", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Number of boxes")
    axes[0].set_title("Zalo 2020 7-Class Distribution (Grouped by street_id)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: COCO size distribution at native resolution
    splits = ["train", "val", "test"]
    sx = np.arange(len(splits))
    sm = [stats["splits"][s]["size_pct"]["small"] for s in splits]
    md = [stats["splits"][s]["size_pct"]["medium"] for s in splits]
    lg = [stats["splits"][s]["size_pct"]["large"] for s in splits]
    w = 0.26
    axes[1].bar(sx - w, sm, width=w, label="small (<32²)", color="#ef4444")
    axes[1].bar(sx, md, width=w, label="medium (32²–96²)", color="#3b82f6")
    axes[1].bar(sx + w, lg, width=w, label="large (≥96²)", color="#22c55e")
    for i in range(len(splits)):
        axes[1].text(i - w, sm[i] + 1.0, f"{sm[i]:.1f}%", ha="center", fontsize=8)
        axes[1].text(i, md[i] + 1.0, f"{md[i]:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + w, lg[i] + 1.0, f"{lg[i]:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(splits)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Percentage of boxes (%)")
    axes[1].set_title("Zalo 2020 Box Sizes (1622×626 Original)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = fig_dir / "zalo_audit_eda.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved EDA plot: {out}")


def verify(out, records, categories, stats, dispositions):
    """Read back every image, label, manifest and COCO file before publishing."""
    owners = {}
    digests = set()
    kept = {row["file_name"] for row in dispositions if row["status"] == "kept"}
    manifest = read_csv(out / "split_manifest.csv")
    rows = {r["file_name"]: r for r in manifest}
    require(len(rows) == len(manifest) == len(kept), "Wrong manifest size")
    require({r["orig_file"] for r in manifest} == kept, "Manifest differs from cleaning decisions")
    totals = stats["cleaning"]
    image_count = totals["raw_images"] - sum(totals.get(k, 0) for k in
        ("exact_md5_removed", "other_copies_removed", "quarantined_images", "empty_dropped"))
    box_count = totals["raw_boxes"] + totals.get("added", 0) - sum(totals.get(k, 0) for k in
        ("boxes_dropped", "quarantined_boxes", "merged_boxes_removed"))
    require(image_count == len(kept), "Image accounting error")
    n_boxes = 0
    max_iou, max_error = 0.0, 0.0
    for s, ratio in SPLIT_RATIOS.items():
        data = json.loads((out / f"annotations_{s}.coco.json").read_text(encoding="utf-8"))
        require(data["categories"] == categories, "COCO category mismatch")
        expected = {name for name, row in rows.items() if row["split"] == s}
        imgs, labels = out / "images" / s, out / "labels" / s
        require({p.name for p in imgs.iterdir()} == expected, f"{s} image mismatch")
        require({p.name for p in labels.iterdir()} == {Path(n).stem + ".txt" for n in expected},
                f"{s} label mismatch")
        require(len(data["images"]) == len(expected) and {i["file_name"] for i in data["images"]} == expected,
                f"{s} COCO inventory mismatch")
        require(abs(len(expected)/image_count - ratio) <= .009, f"{s} image ratio")
        require(abs(len(data["annotations"])/box_count - ratio) <= .025, f"{s} box ratio")
        ann = defaultdict(list)
        for i, obj in enumerate(data["annotations"], 1):
            require(obj["id"] == i, "Duplicate or missing annotation index")
            ann[obj["image_id"]].append(obj)
        counter = Counter()
        for idx, im in enumerate(data["images"], 1):
            name = im["file_name"]
            row = rows[name]
            rec = records[row["orig_file"]]
            require(im["id"] == idx and row["group_id"] == im["group_id"] == rec["group_id"], name)
            for key in (rec["group_id"], rec["scene"], extract_video_prefix(row["orig_file"])):
                if key:
                    require(owners.setdefault(key, s) == s, f"Leaked group {key}")
            digest = hashlib.md5((imgs / name).read_bytes()).hexdigest()
            require(digest == rec["md5"] and rec["pixels"] not in digests, f"Changed or duplicate image {name}")
            digests.add(rec["pixels"])
            w, h = im["width"], im["height"]
            require((w, h) == (rec["width"], rec["height"]), name)
            lines = (labels / (Path(name).stem + ".txt")).read_text(encoding="utf-8").splitlines()
            boxes = ann.pop(idx, [])
            require(0 < len(lines) == len(boxes) == int(row["num_boxes"]) == len(rec["boxes"]), name)
            for line, obj, src in zip(lines, boxes, rec["boxes"]):
                cid, *norm = line.split()
                require(0 <= int(cid) == obj["category_id"] == src["yolo_cls"] < len(categories), name)
                x, y, a, b = obj["bbox"]
                require(obj["bbox"] == src["bbox"] and 0 <= x < x+a <= w and 0 <= y < y+b <= h, name)
                require(abs(obj["area"] - a*b) < .006, name)
                cx, cy, bw, bh = map(float, norm)
                diff = max(abs(cx*w-x-a/2), abs(cy*h-y-b/2), abs(bw*w-a), abs(bh*h-b))
                require(diff < .001, f"YOLO/COCO mismatch {name}")
                max_error = max(max_error, diff)
                counter[int(cid)] += 1
            for a, b in combinations(boxes, 2):
                value = iou(a["bbox"], b["bbox"])
                require(value < .40, f"Unresolved overlap {name}")
                max_iou = max(max_iou, value)
        require(not ann and set(counter) == set(range(len(categories))), f"Orphan annotation or missing class in {s}")
        require(dict(counter) == stats["splits"][s]["class_counts"], f"Class counts differ in {s}")
        n_boxes += sum(counter.values())
    require(n_boxes == box_count, "Box accounting error")
    return dict(images=image_count, boxes=n_boxes, distinct_pixel_hashes=len(digests),
                max_pair_iou=round(max_iou, 6), max_yolo_error_px=round(max_error, 8),
                shared_groups=0, missing_classes=0, status="passed")


def prepare(ds, stage, mapping):
    academic = ds == "academic"
    config = "data_academic.yaml" if academic else "data_zalo_7cls.yaml"
    config = yaml.safe_load((CONFIG / config).read_text(encoding="utf-8"))
    names = config["names"]
    nc = config["nc"]
    taxonomy = mapping["academic_23" if academic else "zalo_7"]
    require(set(names) == set(range(nc)) and len(taxonomy) == nc, "Class count mismatch")
    require(all(taxonomy[str(i)]["raw_id"] == i+1 for i in names), "Mapping ID mismatch")
    require((ROOT / config["path"]).resolve() == (OUTPUT / ds).resolve(), "Dataset path mismatch")
    print(f"Reading and grouping {ds}...", flush=True)
    records, counts = read_records(ds, nc)
    groups, dispositions, log = clean(ds, records, counts)
    print(f"Optimizing {ds} over {len(groups)} groups...", flush=True)
    split = split_groups(groups, nc)
    categories = [{"id": cid, "name": names[cid], "supercategory": "traffic-sign"} for cid in sorted(names)]
    out = stage / ds
    stats = write_yolo_and_coco(out, split, categories, "academic_23" if academic else "zalo_7cls")
    stats["cleaning"] = dict(counts)
    stats["grouping"] = dict(dhash_max_distance=DHASH_MAX_DIST, phash_max_distance=PHASH_MAX_DIST,
                             thumbnail_correlation_above=MIN_CORR[ds])
    for s, items in split.items():
        stats["splits"][s]["groups"] = len({r["group_id"] for r in items})
    if not academic:
        streets = {s: sorted({r["scene"] for r in items}) for s, items in split.items()}
        stats["street_ids"] = streets
        stats["streets_per_split"] = {s: len(ids) for s, ids in streets.items()}
    write_csv(out / "image_audit.csv", dispositions)
    if log:
        write_csv(out / "merged_boxes.csv", log)
    stats["verification"] = verify(out, records, categories, stats, dispositions)
    print(ds, stats["verification"], flush=True)
    plot = plot_academic_eda if academic else plot_zalo_eda
    plot(stats, names, stage / "figures")
    return stats


def publish(stage, backup):
    """Keep the last known export, restoring it on an interrupted rename."""
    moves = [(stage / ds, OUTPUT / ds) for ds in ("academic", "zalo2020")]
    moves += [(p, FIG_DIR / p.name) for p in (stage / "figures").iterdir()]
    undo = []
    try:
        for src, dst in moves:
            require(src.resolve().is_relative_to(stage.resolve()), f"Unsafe staging path {src}")
            require(dst.resolve().is_relative_to(ROOT), f"Unsafe destination {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                prior = backup / dst.name
                require(prior.resolve().is_relative_to(ROOT) and not prior.exists(), str(prior))
                prior.parent.mkdir(parents=True, exist_ok=True)
                dst.rename(prior)
                undo.append((prior, dst))
            src.rename(dst)
            undo.append((dst, src))
    except BaseException:
        for src, dst in reversed(undo):
            src.rename(dst)
        raise
    (stage / "figures").rmdir()
    stage.rmdir()


def main():
    cv2.setNumThreads(1)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stage = ROOT / "data" / f".build_{stamp}"
    backup = ROOT / "data" / "backups" / stamp
    stage.mkdir()
    mapping = json.loads((CONFIG / "qcvn_41_2024_mapping.json").read_text(encoding="utf-8"))
    summary = {ds: prepare(ds, stage, mapping) for ds in ("zalo2020", "academic")}
    (stage / "figures" / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    publish(stage, backup)
    print(f"Verified data in {OUTPUT}. Previous exports in {backup}")


if __name__ == "__main__":
    main()
