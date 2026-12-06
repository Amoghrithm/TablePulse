from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def box_iou_or_containment(box_a: List[float], box_b: List[float]) -> float:
    """Compute max(IoU, intersection / min_area) to catch nested duplicate boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    iou = inter / (area_a + area_b - inter)
    containment = inter / min(area_a, area_b)
    return max(iou, containment)


def remove_duplicate_detections(
    detections: List[Dict[str, Any]], max_overlap: float = 0.68
) -> List[Dict[str, Any]]:
    """Keep highest-confidence box when two detections heavily overlap."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for det in ordered:
        duplicate = False
        for existing in kept:
            if box_iou_or_containment(det["bbox"], existing["bbox"]) >= max_overlap:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def _knee_angle_deg(
    hip_xy: np.ndarray, knee_xy: np.ndarray, ankle_xy: np.ndarray
) -> Optional[float]:
    """Interior angle at the knee in degrees (~160-180 standing, ~35-115 seated)."""
    v1 = np.array([float(hip_xy[0] - knee_xy[0]), float(hip_xy[1] - knee_xy[1])])
    v2 = np.array([float(ankle_xy[0] - knee_xy[0]), float(ankle_xy[1] - knee_xy[1])])
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return None
    cos_v = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def _pose_standing_ratio(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    min_kp_conf: float = 0.35,
) -> Optional[float]:
    """
    Compute signed thigh-to-torso vertical ratio with knee-bend verification
    from COCO 17 keypoints:
      5,6: left/right shoulder   11,12: left/right hip
      13,14: left/right knee     15,16: left/right ankle

    Why signed + knee angle:
      - Standing staff have knees strictly BELOW hips (thigh_dy > 0, ratio ~0.6-1.2)
        and straight legs (knee angle ~160-180 deg, ankle-to-hip / torso > 1.05).
      - Near-side seated guests facing away from an angled CCTV camera have knees
        projecting ABOVE their hips (thigh_dy < 0) and sharply bent knees (~35-95 deg).
        Using abs(thigh_dy) previously flipped negative ratios into false positives.
    """
    ratios: List[float] = []
    for sh_idx, hip_idx, knee_idx, ankle_idx in ((5, 11, 13, 15), (6, 12, 14, 16)):
        if (
            keypoints_conf[sh_idx] >= min_kp_conf
            and keypoints_conf[hip_idx] >= min_kp_conf
            and keypoints_conf[knee_idx] >= min_kp_conf
        ):
            torso_dy = float(keypoints_xy[hip_idx][1] - keypoints_xy[sh_idx][1])
            if torso_dy <= 8.0:
                continue

            # Signed vertical drop from hip to knee: negative means knee is ABOVE hip (seated)
            thigh_dy = float(keypoints_xy[knee_idx][1] - keypoints_xy[hip_idx][1])
            ratio = thigh_dy / torso_dy

            # If ankle is also visible, verify leg isn't clearly bent in a seated pose
            if keypoints_conf[ankle_idx] >= min_kp_conf:
                knee_ang = _knee_angle_deg(
                    keypoints_xy[hip_idx], keypoints_xy[knee_idx], keypoints_xy[ankle_idx]
                )
                leg_ratio = float(keypoints_xy[ankle_idx][1] - keypoints_xy[hip_idx][1]) / torso_dy
                if knee_ang is not None and knee_ang < 125.0 and leg_ratio < 1.05:
                    ratio = min(ratio, 0.0)

            ratios.append(ratio)

    if not ratios:
        return None
    return float(max(ratios))


def match_poses_to_people(
    people: List[Dict[str, Any]],
    poses: List[Dict[str, Any]],
    standing_ratio_threshold: float = 0.42,
    min_kp_conf: float = 0.35,
) -> List[Dict[str, Any]]:
    """Attach posture ('seated' | 'standing') and keypoints to each detected person."""
    for person in people:
        best_pose = None
        best_overlap = 0.30
        for pose in poses:
            ov = box_iou_or_containment(person["bbox"], pose["bbox"])
            if ov > best_overlap:
                best_overlap = ov
                best_pose = pose

        if best_pose is not None:
            person["keypoints"] = best_pose["keypoints"]
            ratio = _pose_standing_ratio(
                best_pose["xy"], best_pose["kconf"], min_kp_conf=min_kp_conf
            )
            person["pose_ratio"] = round(ratio, 3) if ratio is not None else None
            if ratio is not None:
                person["posture"] = "standing" if ratio >= standing_ratio_threshold else "seated"
            else:
                # Fallback heuristic: very tall narrow aspect ratio often indicates standing
                x1, y1, x2, y2 = person["bbox"]
                aspect = (y2 - y1) / max(1.0, (x2 - x1))
                person["posture"] = "standing" if aspect > 2.35 else "seated"
        else:
            person["keypoints"] = None
            person["pose_ratio"] = None
            x1, y1, x2, y2 = person["bbox"]
            aspect = (y2 - y1) / max(1.0, (x2 - x1))
            person["posture"] = "standing" if aspect > 2.35 else "seated"

    return people


def denormalize_polygon(norm_poly: List[List[float]], width: int, height: int) -> np.ndarray:
    pts = np.array([[p[0] * width, p[1] * height] for p in norm_poly], dtype=np.float32)
    return pts


def point_in_polygon(point: Tuple[float, float], polygon_px: np.ndarray) -> bool:
    if len(polygon_px) < 3:
        return False
    res = cv2.pointPolygonTest(polygon_px, (float(point[0]), float(point[1])), False)
    return res >= 0


def point_to_polygon_signed_distance(
    point: Tuple[float, float], polygon_px: np.ndarray
) -> float:
    """Signed distance to polygon edge: positive inside, 0 on edge, negative outside."""
    if len(polygon_px) < 3:
        return -1e9
    return float(cv2.pointPolygonTest(polygon_px, (float(point[0]), float(point[1])), True))


def get_person_seat_anchor(
    person: Dict[str, Any], min_kp_conf: float = 0.30
) -> Tuple[float, float]:
    """
    Compute a perspective-stable seat anchor for a seated person.
    Uses mid-torso (midpoint between visible shoulders 5,6 and hips 11,12) so:
      - Near-side seated guests (whose hips extend below the table zone) still
        anchor inside their table's zone.
      - Far-side seated guests (whose shoulders sit near the top edge) do not
        drift upward into background tables.
    Falls back to hips, slightly-below-shoulders, or 52% down the bbox.
    """
    kps = person.get("keypoints")
    x1, y1, x2, y2 = person["bbox"]
    cx = (x1 + x2) * 0.5
    bh = max(1.0, y2 - y1)

    if kps and len(kps) > 12:
        shoulders = [kps[idx] for idx in (5, 6) if kps[idx][2] >= min_kp_conf]
        hips = [kps[idx] for idx in (11, 12) if kps[idx][2] >= min_kp_conf]

        sh_pt = (
            (
                float(sum(p[0] for p in shoulders) / len(shoulders)),
                float(sum(p[1] for p in shoulders) / len(shoulders)),
            )
            if shoulders
            else None
        )
        hip_pt = (
            (
                float(sum(p[0] for p in hips) / len(hips)),
                float(sum(p[1] for p in hips) / len(hips)),
            )
            if hips
            else None
        )

        if sh_pt is not None and hip_pt is not None:
            return (
                float(0.5 * (sh_pt[0] + hip_pt[0])),
                float(0.5 * (sh_pt[1] + hip_pt[1])),
            )
        if hip_pt is not None:
            return hip_pt
        if sh_pt is not None:
            return (sh_pt[0], float(sh_pt[1] + 0.15 * bh))

    return (float(cx), float(y1 + bh * 0.52))


def get_person_floor_anchor(
    person: Dict[str, Any], min_kp_conf: float = 0.30
) -> Tuple[float, float]:
    """Compute a floor-level anchor for standing staff (ankles if visible, else 80% down bbox)."""
    kps = person.get("keypoints")
    x1, y1, x2, y2 = person["bbox"]
    cx = (x1 + x2) * 0.5
    if kps and len(kps) > 16:
        ankles = [kps[idx] for idx in (15, 16) if kps[idx][2] >= min_kp_conf]
        if ankles:
            return (
                float(sum(a[0] for a in ankles) / len(ankles)),
                float(sum(a[1] for a in ankles) / len(ankles)),
            )
    return (float(cx), float(y1 + (y2 - y1) * 0.80))


def box_anchor_in_polygon(
    bbox: List[float], polygon_px: np.ndarray, mode: str = "center"
) -> bool:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    if mode == "center":
        cy = (y1 + y2) * 0.5
    elif mode == "lower_center":
        cy = y1 + (y2 - y1) * 0.65
    else:
        cy = y2
    return point_in_polygon((cx, cy), polygon_px)


def assign_seat_slots(
    people_centers: List[Tuple[float, float]],
    polygon_px: np.ndarray,
    total_seats: int,
) -> List[int]:
    """Map each seated person's angle relative to table centroid into a unique seat slot."""
    if not people_centers or total_seats <= 0:
        return []
    cx = float(np.mean(polygon_px[:, 0]))
    cy = float(np.mean(polygon_px[:, 1]))

    taken: List[int] = []
    for px, py in people_centers:
        angle = math.atan2(py - cy, px - cx)  # -pi .. pi
        norm_angle = (angle + math.pi) / (2.0 * math.pi)  # 0 .. 1
        slot = int(norm_angle * total_seats) % total_seats
        # Resolve collisions to nearest free slot
        attempts = 0
        while slot in taken and attempts < total_seats:
            slot = (slot + 1) % total_seats
            attempts += 1
        if slot not in taken:
            taken.append(slot)
    return sorted(taken)
