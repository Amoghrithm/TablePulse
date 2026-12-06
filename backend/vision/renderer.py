from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ..models import EngineSettings
from .filters import denormalize_polygon

# BGR Colors matching Royal Blue / Emerald / Amber palette
COLOR_AVAILABLE = (104, 168, 34)      # Emerald green
COLOR_OCCUPIED = (169, 71, 0)         # Royal blue (#0047A9 in BGR)
COLOR_BUSSING = (14, 146, 217)        # Warm amber
COLOR_SEATED_BOX = (196, 108, 16)     # Bright royal blue
COLOR_STAFF_BOX = (139, 116, 100)     # Cool slate

POSE_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _format_timer(seconds: float) -> str:
    s = int(max(0, seconds))
    m, sec = divmod(s, 60)
    return f"{m:02d}:{sec:02d}"


def _draw_pill(
    img: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.48,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    pad_x, pad_y = 7, 4
    x1 = max(2, x)
    y1 = max(2, y - th - pad_y * 2)
    x2 = min(img.shape[1] - 2, x1 + tw + pad_x * 2)
    y2 = min(img.shape[0] - 2, y1 + th + pad_y * 2 + baseline // 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, y2 - pad_y - baseline // 2 + 1),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def render_frame(
    frame: np.ndarray,
    people: List[Dict[str, Any]],
    telemetry: Dict[str, Any],
    settings: EngineSettings,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # 1. Table Polygons & Tabletop Tints
    if settings.show_zones and telemetry.get("tables"):
        overlay = out.copy()
        for t in telemetry["tables"]:
            state = t["state"]
            color = (
                COLOR_OCCUPIED
                if state == "OCCUPIED"
                else COLOR_BUSSING
                if state == "NEEDS_BUSSING"
                else COLOR_AVAILABLE
            )
            zone_px = denormalize_polygon(t["zone_polygon"], w, h).astype(np.int32)
            top_px = denormalize_polygon(t["tabletop_polygon"], w, h).astype(np.int32)

            cv2.fillPoly(overlay, [top_px], color)
            cv2.polylines(out, [zone_px], True, color, 1, cv2.LINE_AA)
            cv2.polylines(out, [top_px], True, color, 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.30, out, 0.70, 0, out)

        if settings.show_labels:
            for t in telemetry["tables"]:
                state = t["state"]
                color = (
                    COLOR_OCCUPIED
                    if state == "OCCUPIED"
                    else COLOR_BUSSING
                    if state == "NEEDS_BUSSING"
                    else COLOR_AVAILABLE
                )
                top_px = denormalize_polygon(t["tabletop_polygon"], w, h)
                cx = int(np.mean(top_px[:, 0]))
                cy = int(np.mean(top_px[:, 1]))
                if state == "OCCUPIED":
                    lbl = f"{t['name']} | {t['guests']}p | {_format_timer(t['dwell_seconds'])}"
                elif state == "NEEDS_BUSSING":
                    lbl = f"{t['name']} | NEEDS CLEANING"
                else:
                    lbl = f"{t['name']} | FREE"
                _draw_pill(out, lbl, (max(8, cx - 70), max(26, cy)), color, scale=0.45)

    # 2. People Boxes & Pose Skeletons
    for p in people:
        x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
        is_standing = settings.enable_standing_filter and p.get("posture") == "standing"
        color = COLOR_STAFF_BOX if is_standing else COLOR_SEATED_BOX

        if settings.show_boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            if settings.show_labels:
                tid_str = f"#{p['track_id']} " if p.get("track_id") is not None else ""
                role_str = "Staff/Standing" if is_standing else "Guest"
                _draw_pill(out, f"{tid_str}{role_str}", (x1, max(20, y1)), color, scale=0.42)

        if settings.show_pose and p.get("keypoints"):
            kps = p["keypoints"]
            for i, j in POSE_EDGES:
                if i < len(kps) and j < len(kps) and kps[i][2] >= 0.35 and kps[j][2] >= 0.35:
                    pt1 = (int(kps[i][0]), int(kps[i][1]))
                    pt2 = (int(kps[j][0]), int(kps[j][1]))
                    cv2.line(out, pt1, pt2, (240, 210, 80), 2, cv2.LINE_AA)
            for kp in kps:
                if kp[2] >= 0.35:
                    cv2.circle(out, (int(kp[0]), int(kp[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)

    return out
