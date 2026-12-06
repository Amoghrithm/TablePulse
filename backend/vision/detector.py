from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from ..models import (
    BUSSING_CLASS_IDS,
    BUSSING_DISH_CLASSES,
    CHAIR_CLASS_ID,
    DINING_TABLE_CLASS_ID,
    EngineSettings,
)
from .filters import _pose_standing_ratio, denormalize_polygon, remove_duplicate_detections

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "models"
TRACKER_CFG = str(Path(__file__).resolve().parent / "botsort_cctv.yaml")


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class VisionDetector:
    """
    Lean single-model live vision pipeline:
      - Live frames: ONLY `yolo26l-pose.pt` (detects people + keypoints + BoT-SORT IDs in 1 pass).
      - On-demand only: `yolo26l.pt` is lazy-loaded strictly for:
          1) AI Auto-Table calibration (dining tables + chairs)
          2) Cropped empty-table cleanliness / bussing checks
    """

    def __init__(
        self,
        pose_model_name: str = "yolo26l-pose.pt",
        aux_model_name: str = "yolo26l.pt",
    ) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.device = select_device()
        self.pose_model_path = str(MODELS_DIR / pose_model_name)
        self.aux_model_path = str(MODELS_DIR / aux_model_name)

        self.pose_model = YOLO(self.pose_model_path)
        self._aux_model: Optional[YOLO] = None

    def _get_aux_model(self) -> YOLO:
        if self._aux_model is None:
            self._aux_model = YOLO(self.aux_model_path)
        return self._aux_model

    def reset_tracker(self) -> None:
        """Safely reset BoT-SORT tracker state when switching or restarting a video."""
        predictor = getattr(self.pose_model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            # Never assign None — Ultralytics calls len(predictor.trackers)
            predictor.trackers = []

    def detect_people(
        self, frame: np.ndarray, settings: EngineSettings
    ) -> List[Dict[str, Any]]:
        """
        Single-pass YOLO26-Pose detection + BoT-SORT tracking + seated/standing classification.
        """
        if settings.enable_tracking:
            results = self.pose_model.track(
                frame,
                persist=True,
                tracker=TRACKER_CFG,
                conf=settings.person_conf,
                device=self.device,
                verbose=False,
            )
        else:
            results = self.pose_model.predict(
                frame,
                conf=settings.person_conf,
                device=self.device,
                verbose=False,
            )

        people: List[Dict[str, Any]] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return people

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        ids_list = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else [None] * len(xyxy_list)
        )

        kps_xy_list = (
            results[0].keypoints.xy.cpu().numpy()
            if results[0].keypoints is not None
            else [None] * len(xyxy_list)
        )
        kps_conf_list = (
            results[0].keypoints.conf.cpu().numpy()
            if (results[0].keypoints is not None and results[0].keypoints.conf is not None)
            else [None] * len(xyxy_list)
        )

        for xyxy, conf, track_id, kxy, kconf in zip(
            xyxy_list, conf_list, ids_list, kps_xy_list, kps_conf_list
        ):
            bbox = [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]
            ratio = None
            keypoints_out = None

            if kxy is not None and kconf is not None:
                ratio = _pose_standing_ratio(kxy, kconf, min_kp_conf=settings.pose_conf)
                keypoints_out = [
                    [float(pt[0]), float(pt[1]), float(c)]
                    for pt, c in zip(kxy, kconf)
                ]

            if ratio is not None:
                posture = "standing" if ratio >= settings.standing_ratio else "seated"
            else:
                # Fallback heuristic when knees are occluded
                aspect = (bbox[3] - bbox[1]) / max(1.0, (bbox[2] - bbox[0]))
                posture = "standing" if aspect > 2.35 else "seated"

            people.append(
                {
                    "bbox": bbox,
                    "conf": float(conf),
                    "track_id": int(track_id) if track_id is not None else None,
                    "posture": posture,
                    "pose_ratio": round(ratio, 3) if ratio is not None else None,
                    "keypoints": keypoints_out,
                }
            )

        return remove_duplicate_detections(people, max_overlap=settings.duplicate_iou)

    def check_table_needs_cleaning(
        self,
        frame: np.ndarray,
        tabletop_polygon_norm: List[List[float]],
        conf: float = 0.22,
    ) -> Tuple[bool, List[str]]:
        """
        Crop just the empty table's tabletop from the full-res frame and check
        strictly for leftover dishes/glasses/food. Runs ONLY when a table is empty/bussing.
        """
        h, w = frame.shape[:2]
        poly_px = denormalize_polygon(tabletop_polygon_norm, w, h)
        x1 = max(0, int(np.min(poly_px[:, 0])) - 12)
        y1 = max(0, int(np.min(poly_px[:, 1])) - 12)
        x2 = min(w, int(np.max(poly_px[:, 0])) + 12)
        y2 = min(h, int(np.max(poly_px[:, 1])) + 12)

        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return False, []

        crop = frame[y1:y2, x1:x2]
        # Mask pixels outside the polygon so neighboring tables don't trigger false positives
        local_poly = (poly_px - np.array([[x1, y1]], dtype=np.float32)).astype(np.int32)
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [local_poly], 255)
        masked_crop = cv2.bitwise_and(crop, crop, mask=mask)

        aux = self._get_aux_model()
        res = aux.predict(
            masked_crop,
            classes=BUSSING_CLASS_IDS,
            conf=conf,
            device=self.device,
            verbose=False,
        )

        found: List[str] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            cls_ids = res[0].boxes.cls.cpu().numpy().astype(int)
            for cid in cls_ids:
                if cid in BUSSING_DISH_CLASSES:
                    found.append(BUSSING_DISH_CLASSES[cid])

        return len(found) > 0, found

    def detect_furniture(
        self, frame: np.ndarray, conf: float = 0.25
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """Detect dining tables (60) and chairs (56) for automatic table zone calibration."""
        aux = self._get_aux_model()
        res = aux.predict(
            frame,
            classes=[DINING_TABLE_CLASS_ID, CHAIR_CLASS_ID],
            conf=conf,
            device=self.device,
            verbose=False,
        )
        tables: List[List[float]] = []
        chairs: List[List[float]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xyxy_list = res[0].boxes.xyxy.cpu().numpy()
            cls_list = res[0].boxes.cls.cpu().numpy().astype(int)
            for xyxy, cls_id in zip(xyxy_list, cls_list):
                box = [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]
                if cls_id == DINING_TABLE_CLASS_ID:
                    tables.append(box)
                elif cls_id == CHAIR_CLASS_ID:
                    chairs.append(box)
        return tables, chairs
