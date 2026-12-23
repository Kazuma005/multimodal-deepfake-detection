"""Manifest CSV -> model inputs. Columns: image,label,caption,parent_id,type,split"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

SIZE, BLOCK = 224, 8
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# Orthonormal 8x8 DCT-II basis and the 16 lowest frequencies.
_k = np.arange(BLOCK)
DCT = np.sqrt(2 / BLOCK) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * BLOCK))
DCT[0] /= np.sqrt(2)
DCT = DCT.astype(np.float32)
BANDS = sorted(((u, v) for u in _k for v in _k), key=lambda p: (p[0] + p[1], p[0]))[:16]


def dct_features(gray):
    """(224,224) array in [0,1] -> (16,28,28) log-magnitude block DCT."""
    n = SIZE // BLOCK
    blocks = gray.reshape(n, BLOCK, n, BLOCK).transpose(0, 2, 1, 3)
    coefficients = DCT @ blocks @ DCT.T
    return np.log1p(np.abs(np.stack([coefficients[..., u, v] for u, v in BANDS])))


def load_image(path):
    """Resize the short side, then centre crop, keeping the aspect ratio."""
    with Image.open(path) as im:
        image = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"),
                             (SIZE, SIZE), Image.BICUBIC)
    rgb = (np.asarray(image, np.float32) / 255 - CLIP_MEAN) / CLIP_STD
    gray = np.asarray(image.convert("L"), np.float32) / 255
    return (torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
            torch.from_numpy(dct_features(gray)))


def assign_split(parent_id):
    """Stable 80/10/10. A real image and its edits always share a split."""
    bucket = int(hashlib.md5(parent_id.encode()).hexdigest(), 16) % 10
    return "val" if bucket == 8 else "test" if bucket == 9 else "train"


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    needed = {"image", "label", "caption", "parent_id"}
    if not rows or not needed <= set(rows[0]):
        raise SystemExit(f"Manifest needs rows and columns {sorted(needed)}")
    splits = {}
    for row in rows:
        if row["label"] not in ("0", "1"):
            raise SystemExit(f"label must be 0 (real) or 1 (fake): {row}")
        if not row["caption"] or not row["parent_id"]:
            raise SystemExit(f"Empty caption or parent_id: {row}")
        row["split"] = row.get("split") or assign_split(row["parent_id"])
        row["type"] = row.get("type") or "none"
        if splits.setdefault(row["parent_id"], row["split"]) != row["split"]:
            raise SystemExit(f"Leakage: {row['parent_id']} is in two splits")
    return rows


class ManifestDataset(Dataset):
    def __init__(self, rows, root, tokenizer):
        self.rows, self.root, self.tokenizer = rows, Path(root), tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        pixels, dct = load_image(self.root / row["image"])
        text = self.tokenizer(row["caption"], padding="max_length", truncation=True,
                              max_length=77, return_tensors="pt")
        return {"pixel_values": pixels, "dct": dct,
                "input_ids": text["input_ids"][0],
                "attention_mask": text["attention_mask"][0],
                "label": torch.tensor(float(row["label"]))}
