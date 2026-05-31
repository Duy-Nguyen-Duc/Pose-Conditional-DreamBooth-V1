"""Fixed joint / skeleton constants (COCO-18 index order).

Shared pose-graph definitions used by PoseExtractor: joint names, the limb
connection table with draw colors, a handful of demo poses, and the facial
limb pairs that get suppressed in body-only conditioning.
"""
from __future__ import annotations

from typing import Optional

QUAD_JOINT_NAMES = [
    "nose",             # 0
    "neck",             # 1
    "right_shoulder",   # 2  (front)
    "right_elbow",      # 3  (front knee)
    "right_wrist",      # 4  (front paw)
    "left_shoulder",    # 5  (front)
    "left_elbow",       # 6  (front knee)
    "left_wrist",       # 7  (front paw)
    "right_hip",        # 8
    "right_knee",       # 9
    "right_ankle",      # 10 (rear paw)
    "left_hip",         # 11
    "left_knee",        # 12
    "left_ankle",       # 13 (rear paw)
    "right_eye",        # 14
    "left_eye",         # 15
    "right_ear",        # 16
    "left_ear",         # 17
]
JOINT_IDX = {n: i for i, n in enumerate(QUAD_JOINT_NAMES)}

# Skeleton limb pairs (indices) + BGR draw color — matches OpenPose convention
LIMBS: list[tuple[int, int, tuple[int, int, int]]] = [
    (1,  2,  (255,   0,   0)),   # neck → R.front shoulder
    (1,  5,  (255,  85,   0)),   # neck → L.front shoulder
    (2,  3,  (255, 170,   0)),   # R.front shoulder → R.front knee
    (3,  4,  (255, 255,   0)),   # R.front knee → R.front paw
    (5,  6,  (170, 255,   0)),   # L.front shoulder → L.front knee
    (6,  7,  ( 85, 255,   0)),   # L.front knee → L.front paw
    (1,  8,  (  0, 255,   0)),   # neck → R.hip
    (8,  9,  (  0, 255,  85)),   # R.hip → R.knee
    (9, 10,  (  0, 255, 170)),   # R.knee → R.rear paw
    (1, 11,  (  0, 255, 255)),   # neck → L.hip
    (11,12,  (  0, 170, 255)),   # L.hip → L.knee
    (12,13,  (  0,  85, 255)),   # L.knee → L.rear paw
    (1,  0,  (  0,   0, 255)),   # neck → nose
    (0, 14,  ( 85,   0, 255)),   # nose → R.eye
    (14,16,  (170,   0, 255)),   # R.eye → R.ear
    (0, 15,  (255,   0, 255)),   # nose → L.eye
    (15,17,  (255,   0, 170)),   # L.eye → L.ear
    (2, 16,  (255,   0,  85)),   # R.shoulder → R.ear
    (5, 17,  (128,   0,   0)),   # L.shoulder → L.ear
]

# Demo poses (COCO-18 order, canvas 1024×1024)
DEMO_POSES: dict[str, list[Optional[tuple[int, int]]]] = {
    "sitting": [
        (512, 175),   # 0 nose
        (512, 285),   # 1 neck
        (430, 345),   # 2 R.shoulder
        (390, 490),   # 3 R.elbow
        (375, 650),   # 4 R.paw
        (594, 345),   # 5 L.shoulder
        (634, 490),   # 6 L.elbow
        (649, 650),   # 7 L.paw
        (430, 595),   # 8 R.hip
        (405, 745),   # 9 R.knee
        (400, 875),   # 10 R.rear paw
        (594, 595),   # 11 L.hip
        (619, 745),   # 12 L.knee
        (624, 875),   # 13 L.rear paw
        (548, 145),   # 14 R.eye
        (476, 145),   # 15 L.eye
        (578, 115),   # 16 R.ear
        (446, 115),   # 17 L.ear
    ],
    "standing": [
        (740, 285),   # 0 nose
        (635, 335),   # 1 neck
        (565, 355),   # 2 R.shoulder
        (545, 500),   # 3 R.elbow
        (540, 668),   # 4 R.paw
        (515, 360),   # 5 L.shoulder
        (495, 505),   # 6 L.elbow
        (490, 668),   # 7 L.paw
        (355, 365),   # 8 R.hip
        (325, 510),   # 9 R.knee
        (320, 670),   # 10 R.rear paw
        (305, 370),   # 11 L.hip
        (275, 515),   # 12 L.knee
        (270, 670),   # 13 L.rear paw
        (775, 250),   # 14 R.eye
        (710, 255),   # 15 L.eye
        (810, 220),   # 16 R.ear
        (700, 225),   # 17 L.ear
    ],
    "lying": [
        (800, 410),   # 0 nose
        (690, 450),   # 1 neck
        (595, 428),   # 2 R.shoulder
        (488, 418),   # 3 R.elbow
        (372, 412),   # 4 R.paw
        (585, 475),   # 5 L.shoulder
        (478, 468),   # 6 L.elbow
        (362, 462),   # 7 L.paw
        (462, 555),   # 8 R.hip
        (335, 560),   # 9 R.knee
        (218, 558),   # 10 R.rear paw
        (452, 595),   # 11 L.hip
        (325, 600),   # 12 L.knee
        (208, 598),   # 13 L.rear paw
        (838, 378),   # 14 R.eye
        (770, 382),   # 15 L.eye
        (870, 352),   # 16 R.ear
        (760, 356),   # 17 L.ear
    ],
    "jumping": [
        (512, 145),   # 0 nose
        (512, 258),   # 1 neck
        (418, 300),   # 2 R.shoulder
        (335, 205),   # 3 R.elbow  (front legs raised)
        (282, 122),   # 4 R.paw
        (606, 300),   # 5 L.shoulder
        (689, 205),   # 6 L.elbow
        (742, 122),   # 7 L.paw
        (388, 458),   # 8 R.hip
        (308, 590),   # 9 R.knee   (rear legs tucked back)
        (258, 718),   # 10 R.paw
        (636, 458),   # 11 L.hip
        (716, 590),   # 12 L.knee
        (766, 718),   # 13 L.paw
        (550, 112),   # 14 R.eye
        (474, 112),   # 15 L.eye
        (588,  82),   # 16 R.ear
        (436,  82),   # 17 L.ear
    ],
}

# Face/ear limb pairs suppressed when body_only=True (no quadruped analogue;
# they corrupt the skeleton on extreme poses).
FACE_LIMB_PAIRS: frozenset[tuple[int, int]] = frozenset({
    (0,  14),   # nose       → R.eye
    (0,  15),   # nose       → L.eye
    (14, 16),   # R.eye      → R.ear
    (15, 17),   # L.eye      → L.ear
    (2,  16),   # R.shoulder → R.ear
    (5,  17),   # L.shoulder → L.ear
})
