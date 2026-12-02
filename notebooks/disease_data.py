"""Leak-free splits for the augmented plant disease dataset.

The dataset contains flipped, rotated and recoloured copies of each photo, and
copies of one photo appear in both `train` and `valid`. Splits here are made by
source photo. Kept in a module so data loading workers can import it on Windows.
"""
import os
import random
import re
from collections import defaultdict

from PIL import Image
from torch.utils.data import Dataset

ROOT = '../archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)'

# Suffixes the dataset's authors added, e.g. _flipLR, _new30degFlipLR, _newPixel25
SUFFIX = re.compile(r'(_(flip(LR|TB)|\d+deg|new\d+deg\w*|newGRR|newGGR|newPixel\w*))+$', re.I)


def source_of(path):
    """Identify the original photo a file was made from."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = SUFFIX.sub('', stem)
    stem = re.sub(r'\s*\(\d+\)$| copy ?\d*$', '', stem)
    return os.path.basename(os.path.dirname(path)), SUFFIX.sub('', stem).strip().lower()


def openable(path):
    """Allow paths over 260 characters on Windows, which this dataset has."""
    return chr(92) * 2 + '?' + chr(92) + os.path.abspath(path) if os.name == 'nt' else path


def list_split(split, root=ROOT):
    """Return (class names, [(path, class index)]) in sorted folder order."""
    base = os.path.join(root, split)
    classes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    items = []
    for index, name in enumerate(classes):
        folder = os.path.join(base, name)
        items += [(os.path.join(folder, f), index) for f in sorted(os.listdir(folder))
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return classes, items


def make_splits(root=ROOT, holdout=0.1, seed=2):
    """Return classes, train, selection, test, clean and the supplied valid items.

    selection: source photos held out of `train`, for early stopping and the threshold.
    test:      source photos held out of `train`, covering every class.
    clean:     source photos in `valid` that are absent from `train`. These are also new
               to a model trained on the supplied `train` folder, but miss some classes.
    """
    classes, train_all = list_split('train', root)
    valid_classes, valid = list_split('valid', root)
    assert classes == valid_classes

    groups = defaultdict(list)
    for item in train_all:
        groups[source_of(item[0])].append(item)
    by_class = defaultdict(list)
    for key in groups:
        by_class[key[0]].append(key)

    rng = random.Random(seed)
    train, selection, test = [], [], []
    for name in classes:
        keys = sorted(by_class[name])
        rng.shuffle(keys)
        cut = max(1, int(len(keys) * holdout))
        # One image per held-out source, so each photo counts once
        selection += [sorted(groups[k])[0] for k in keys[:cut]]
        test += [sorted(groups[k])[0] for k in keys[cut:2 * cut]]
        for k in keys[2 * cut:]:
            train += groups[k]

    clean = {}
    for item in valid:
        key = source_of(item[0])
        if key not in groups:
            clean.setdefault(key, item)
    return classes, train, selection, test, sorted(clean.values()), valid


class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(openable(path)) as image:
            return self.transform(image.convert('RGB')), label
