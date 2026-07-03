"""CSIG Real-IAD-Variety dataset adapters for the Dinomaly repo.

Drop this file into the root of a cloned guojiajeremy/Dinomaly checkout
(next to dataset.py / utils.py). It exposes datasets that read the CSIG
competition layout directly:

    <root>/<class>/<Sxxxx>/<view>.png      view in 0..4

Train samples are all normal (no labels, no GT masks) -> unsupervised.
Test_A has the same layout; we have no GT, so the test dataset is only used
to drive inference, not the repo's AUROC evaluation.

We flatten each (sample, view) into one image. The group id "<class>/<Sxxxx>"
and the view index are returned so the submission writer can regroup the 5
views back into one CSV row + 5 masks.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image

VIEWS = range(5)


def list_class_dirs(root: str):
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir())


class CSIGTrainDataset(torch.utils.data.Dataset):
    """All normal training images for one class, flattened over views."""

    def __init__(self, root: str, category: str, transform):
        self.transform = transform
        self.category = category
        class_dir = Path(root) / category
        self.items: list[str] = []
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for v in VIEWS:
                p = sample_dir / f"{v}.png"
                if p.exists():
                    self.items.append(str(p))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img = Image.open(self.items[idx]).convert("RGB")
        img = self.transform(img)
        # label 0 == normal; matches the repo's (img, label) train contract.
        return img, 0


class CSIGTestDataset(torch.utils.data.Dataset):
    """Test images for one class, flattened over views.

    Returns (img, group, view) so the submission writer can regroup.
    There are no GT masks; this dataset is for inference only.
    """

    def __init__(self, root: str, category: str, transform):
        self.transform = transform
        self.category = category
        class_dir = Path(root) / category
        self.items: list[tuple[str, str, int]] = []
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            group = f"{category}/{sample_dir.name}"
            for v in VIEWS:
                p = sample_dir / f"{v}.png"
                if p.exists():
                    self.items.append((str(p), group, v))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, group, view = self.items[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, group, view
