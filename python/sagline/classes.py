"""Sagline point classes and the mapping from each dataset's labels.

The onboard core predicts six classes. Ground comes from the ground filter;
the other five come from the voxel classifier.
"""

import numpy as np

GROUND, VEGETATION, WIRE, SUPPORT, BUILDING, OTHER = range(6)
NAMES = ["ground", "vegetation", "wire", "support", "building", "other"]
NUM_CLASSES = len(NAMES)
UNLABELED = 255

# DALES 2 class ids (dataset card, huggingface.co/datasets/mbendjilali/DALES-2)
DALES2_NAMES = {
    0: "ground", 1: "vegetation", 2: "car", 3: "powerline", 4: "fence",
    5: "tree", 6: "pick-up", 7: "van & truck", 8: "heavy-duty",
    9: "utility pole", 10: "light pole", 11: "traffic pole",
    12: "habitat", 13: "complex", 14: "annex",
}

_DALES2_TO_SAGLINE = {
    0: GROUND,
    1: VEGETATION, 5: VEGETATION,
    3: WIRE,
    9: SUPPORT,
    12: BUILDING, 13: BUILDING, 14: BUILDING,
    2: OTHER, 4: OTHER, 6: OTHER, 7: OTHER, 8: OTHER, 10: OTHER, 11: OTHER,
}

DALES2_TREE = 5
DALES2_POWERLINE = 3
DALES2_UTILITY_POLE = 9


def dales2_to_sagline(labels: np.ndarray) -> np.ndarray:
    """Map DALES 2 class ids to Sagline class ids (unknown ids become UNLABELED)."""
    lut = np.full(256, UNLABELED, dtype=np.uint8)
    for k, v in _DALES2_TO_SAGLINE.items():
        lut[k] = v
    return lut[labels.astype(np.uint8)]
