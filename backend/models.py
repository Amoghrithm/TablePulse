from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


# Strictly dish/glassware/food classes checked ONLY on cropped empty tables
# to determine if a vacated table needs cleaning (bussing).
BUSSING_DISH_CLASSES: Dict[int, str] = {
    39: "Bottle",
    40: "Wine Glass",
    41: "Cup",
    42: "Fork",
    43: "Knife",
    44: "Spoon",
    45: "Bowl / Plate",
    48: "Food",
    52: "Food",
    53: "Food",
    54: "Pastry",
    55: "Dessert",
}

DINING_TABLE_CLASS_ID = 60
CHAIR_CLASS_ID = 56
PERSON_CLASS_ID = 0
BUSSING_CLASS_IDS = list(BUSSING_DISH_CLASSES.keys())


class TableZone(BaseModel):
    id: str
    name: str
    seats: int = Field(default=4, ge=1, le=20)
    shape: Literal["rect", "round"] = "rect"
    # Normalized coordinates [0..1] so zones scale seamlessly across resolutions
    zone_polygon: List[List[float]] = Field(..., min_length=3)
    tabletop_polygon: Optional[List[List[float]]] = None


class TableZonesPayload(BaseModel):
    zones: List[TableZone]


class EngineSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    person_conf: float = Field(default=0.30, ge=0.10, le=0.90)
    pose_conf: float = Field(default=0.35, ge=0.10, le=0.90)
    bussing_conf: float = Field(default=0.22, ge=0.10, le=0.80)
    standing_ratio: float = Field(default=0.42, ge=0.15, le=0.95)
    enable_standing_filter: bool = True
    enable_bussing_check: bool = True
    enable_tracking: bool = True
    occupy_seconds: float = Field(default=1.5, ge=0.2, le=30.0)
    free_seconds: float = Field(default=2.0, ge=0.2, le=30.0)
    count_up_seconds: float = Field(default=1.5, ge=0.2, le=15.0)
    count_down_seconds: float = Field(default=6.0, ge=0.5, le=60.0)
    duplicate_iou: float = Field(default=0.68, ge=0.30, le=0.95)
    frame_skip: int = Field(default=1, ge=1, le=5)
    playback_speed: float = Field(default=1.0, ge=0.25, le=4.0)
    loop_video: bool = True
    # HUD overlay toggles
    show_boxes: bool = True
    show_pose: bool = False
    show_zones: bool = True
    show_labels: bool = True


class StreamSourceRequest(BaseModel):
    url: str
    name: Optional[str] = "Live Camera Stream"


class ControlRequest(BaseModel):
    action: Literal["play", "pause", "restart", "seek"]
    value: Optional[float] = None
