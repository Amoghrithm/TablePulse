from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from ..models import TableZone
from .detector import VisionDetector
from .filters import box_iou_or_containment


def _merge_boxes(boxes: List[List[float]], iou_thresh: float = 0.40) -> List[Tuple[List[float], int]]:
    """Cluster overlapping detections across sampled frames and average their coordinates."""
    clusters: List[List[List[float]]] = []
    for b in boxes:
        placed = False
        for cluster in clusters:
            rep = np.mean(cluster, axis=0).tolist()
            if box_iou_or_containment(b, rep) >= iou_thresh:
                cluster.append(b)
                placed = True
                break
        if not placed:
            clusters.append([b])

    merged: List[Tuple[List[float], int]] = []
    for cluster in clusters:
        avg_box = np.mean(cluster, axis=0).tolist()
        merged.append((avg_box, len(cluster)))
    # Sort left-to-right, top-to-bottom for intuitive Table 1..N numbering
    merged.sort(key=lambda item: (round(item[0][1] / 120.0), item[0][0]))
    return merged


def _box_to_norm_poly(box: List[float], w: int, h: int, pad_x: float = 0.0, pad_y: float = 0.0) -> List[List[float]]:
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    nx1 = max(0.01, min(0.99, (x1 - bw * pad_x) / w))
    ny1 = max(0.01, min(0.99, (y1 - bh * pad_y) / h))
    nx2 = max(0.01, min(0.99, (x2 + bw * pad_x) / w))
    ny2 = max(0.01, min(0.99, (y2 + bh * pad_y) / h))
    return [
        [round(nx1, 4), round(ny1, 4)],
        [round(nx2, 4), round(ny1, 4)],
        [round(nx2, 4), round(ny2, 4)],
        [round(nx1, 4), round(ny2, 4)],
    ]


def auto_detect_tables(video_path: str, detector: VisionDetector, sample_frames: int = 8) -> List[TableZone]:
    """
    Sample evenly-spaced frames from a video and run YOLO26 to auto-discover
    dining tables and estimate seat capacity from nearby chairs.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    indices = (
        np.linspace(0, max(0, total_frames - 1), num=min(sample_frames, max(1, total_frames)), dtype=int).tolist()
        if total_frames > 0
        else [0]
    )

    all_tables: List[List[float]] = []
    all_chairs: List[List[float]] = []

    for idx in indices:
        if total_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        tables, chairs = detector.detect_furniture(frame, conf=0.22)
        all_tables.extend(tables)
        all_chairs.extend(chairs)

    cap.release()

    merged_tables = _merge_boxes(all_tables, iou_thresh=0.38)
    merged_chairs = _merge_boxes(all_chairs, iou_thresh=0.45)

    # Filter out single-frame noise if we sampled multiple frames
    min_hits = 2 if len(indices) >= 4 else 1
    stable_tables = [b for b, hits in merged_tables if hits >= min_hits]
    if not stable_tables:
        stable_tables = [b for b, _ in merged_tables]

    zones: List[TableZone] = []
    for i, tbox in enumerate(stable_tables[:16], start=1):
        # Count nearby chairs to estimate seat count
        tx1, ty1, tx2, ty2 = tbox
        tw, th = tx2 - tx1, ty2 - ty1
        expanded = [tx1 - tw * 0.45, ty1 - th * 0.45, tx2 + tw * 0.45, ty2 + th * 0.45]
        nearby_chairs = 0
        for cbox, _ in merged_chairs:
            ccx = (cbox[0] + cbox[2]) * 0.5
            ccy = (cbox[1] + cbox[3]) * 0.5
            if expanded[0] <= ccx <= expanded[2] and expanded[1] <= ccy <= expanded[3]:
                nearby_chairs += 1

        seats = max(2, min(8, nearby_chairs if nearby_chairs >= 2 else 4))
        zones.append(
            TableZone(
                id=f"T{i}",
                name=f"Table {i}",
                seats=seats,
                shape="rect",
                tabletop_polygon=_box_to_norm_poly(tbox, w, h, pad_x=0.0, pad_y=0.0),
                zone_polygon=_box_to_norm_poly(tbox, w, h, pad_x=0.22, pad_y=0.22),
            )
        )

    return zones
