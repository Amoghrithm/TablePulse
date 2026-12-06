from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..database import Database
from ..models import EngineSettings, TableZone
from .filters import (
    assign_seat_slots,
    denormalize_polygon,
    get_person_floor_anchor,
    get_person_seat_anchor,
    point_in_polygon,
    point_to_polygon_signed_distance,
)


@dataclass
class TableRuntime:
    zone: TableZone
    state: str = "AVAILABLE"  # AVAILABLE | OCCUPIED | NEEDS_BUSSING
    present_frames: int = 0
    empty_frames: int = 0
    locked_guests: int = 0
    recent_counts: Deque[int] = field(default_factory=lambda: deque(maxlen=12))
    pending_up_frames: int = 0
    pending_down_frames: int = 0
    occupied_since_sec: Optional[float] = None
    peak_guests: int = 0
    waiter_visits: int = 0
    waiter_present_prev: bool = False
    staff_at_table: bool = False
    taken_seats: List[int] = field(default_factory=list)
    # On-demand empty-table cleanliness state
    last_clean_check_sec: float = -10.0
    bussing_reason: List[str] = field(default_factory=list)
    clean_confirm_streak: int = 0


class RestaurantTracker:
    """
    Lean, high-accuracy per-table analytics engine:
      - 3-state table lifecycle: AVAILABLE -> OCCUPIED -> NEEDS_BUSSING -> AVAILABLE
      - Asymmetric count locking (anti-flicker)
      - Waiter visit counting via pose-filtered standing staff
      - On-demand cropped cleanliness check strictly when a table empties / needs bussing
    """

    def __init__(self, db: Database, video_id: str, fps: float = 30.0) -> None:
        self.db = db
        self.video_id = video_id
        self.fps = max(1.0, float(fps))
        self.tables: Dict[str, TableRuntime] = {}
        self._last_snapshot_sec: float = -10.0

    def set_zones(self, zones: List[TableZone]) -> None:
        new_tables: Dict[str, TableRuntime] = {}
        for z in zones:
            if z.id in self.tables:
                rt = self.tables[z.id]
                rt.zone = z
                new_tables[z.id] = rt
            else:
                new_tables[z.id] = TableRuntime(zone=z)
        self.tables = new_tables

    def reset_state(self) -> None:
        for rt in self.tables.values():
            rt.state = "AVAILABLE"
            rt.present_frames = 0
            rt.empty_frames = 0
            rt.locked_guests = 0
            rt.recent_counts.clear()
            rt.pending_up_frames = 0
            rt.pending_down_frames = 0
            rt.occupied_since_sec = None
            rt.peak_guests = 0
            rt.waiter_visits = 0
            rt.waiter_present_prev = False
            rt.staff_at_table = False
            rt.taken_seats = []
            rt.last_clean_check_sec = -10.0
            rt.bussing_reason = []
            rt.clean_confirm_streak = 0
        self._last_snapshot_sec = -10.0

    def update(
        self,
        frame: np.ndarray,
        video_time_sec: float,
        people: List[Dict[str, Any]],
        settings: EngineSettings,
        cleanliness_checker: Optional[
            Callable[[np.ndarray, List[List[float]], float], Tuple[bool, List[str]]]
        ] = None,
    ) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        eff_fps = max(1.0, self.fps / max(1, settings.frame_skip))

        # Precompute pixel polygons for every table once per frame
        table_polys: Dict[str, Tuple[np.ndarray, List[List[float]], np.ndarray]] = {}
        for tid, rt in self.tables.items():
            zone_px = denormalize_polygon(rt.zone.zone_polygon, w, h)
            top_poly_norm = rt.zone.tabletop_polygon or rt.zone.zone_polygon
            top_px = denormalize_polygon(top_poly_norm, w, h)
            table_polys[tid] = (zone_px, top_poly_norm, top_px)

        seated_people = [
            p for p in people
            if (not settings.enable_standing_filter) or p.get("posture") != "standing"
        ]
        standing_people = [
            p for p in people
            if settings.enable_standing_filter and p.get("posture") == "standing"
        ]

        occupy_frames = max(1, int(settings.occupy_seconds * eff_fps))
        free_frames = max(1, int(settings.free_seconds * eff_fps))
        up_frames = max(1, int(settings.count_up_seconds * eff_fps))
        down_frames = max(1, int(settings.count_down_seconds * eff_fps))

        table_summaries: List[Dict[str, Any]] = []

        # Exclusive 1-to-1 assignment: each seated person belongs to at most ONE table
        # (resolved by highest signed distance to tabletop_polygon when angled zones overlap)
        seated_by_table: Dict[str, List[Dict[str, Any]]] = {tid: [] for tid in self.tables}
        for p in seated_people:
            anchor = get_person_seat_anchor(p)
            best_tid: Optional[str] = None
            best_score = -1e9
            for tid, (zone_px, _, top_px) in table_polys.items():
                if point_in_polygon(anchor, zone_px):
                    score = point_to_polygon_signed_distance(anchor, top_px)
                    if score > best_score:
                        best_score = score
                        best_tid = tid
            if best_tid is not None:
                seated_by_table[best_tid].append(p)

        # Exclusive 1-to-1 assignment for standing staff using floor-level anchor
        staff_by_table: Dict[str, List[Dict[str, Any]]] = {tid: [] for tid in self.tables}
        for p in standing_people:
            anchor = get_person_floor_anchor(p)
            best_tid = None
            best_score = -1e9
            for tid, (zone_px, _, top_px) in table_polys.items():
                if point_in_polygon(anchor, zone_px):
                    score = point_to_polygon_signed_distance(anchor, top_px)
                    if score > best_score:
                        best_score = score
                        best_tid = tid
            if best_tid is not None:
                staff_by_table[best_tid].append(p)

        for tid, rt in self.tables.items():
            zone_px, top_poly_norm, top_px = table_polys[tid]

            # 1. Exclusively matched seated guests and standing staff in zone
            in_zone_seated = seated_by_table[tid]
            in_zone_staff = staff_by_table[tid]

            rt.staff_at_table = len(in_zone_staff) > 0
            if rt.staff_at_table and not rt.waiter_present_prev and rt.state == "OCCUPIED":
                rt.waiter_visits += 1
                self.db.log_event(
                    self.video_id,
                    "staff_visit",
                    f"Staff checked {rt.zone.name} (visit #{rt.waiter_visits})",
                    table_id=tid,
                    table_name=rt.zone.name,
                )
            rt.waiter_present_prev = rt.staff_at_table

            # 2. Occupancy state machine & asymmetric count locking
            raw_count = len(in_zone_seated)

            if raw_count > 0:
                rt.present_frames += 1
                rt.empty_frames = 0
                rt.recent_counts.append(raw_count)

                if rt.state != "OCCUPIED" and rt.present_frames >= occupy_frames:
                    rt.state = "OCCUPIED"
                    rt.occupied_since_sec = video_time_sec
                    rt.locked_guests = raw_count
                    rt.peak_guests = raw_count
                    rt.waiter_visits = 0
                    rt.bussing_reason = []
                    rt.clean_confirm_streak = 0
                    self.db.log_event(
                        self.video_id,
                        "table_occupied",
                        f"{rt.zone.name} occupied by {raw_count} guest(s)",
                        table_id=tid,
                        table_name=rt.zone.name,
                        meta={"guests": raw_count},
                    )
                elif rt.state == "OCCUPIED":
                    median_count = int(round(float(np.median(list(rt.recent_counts)))))
                    if median_count > rt.locked_guests:
                        rt.pending_up_frames += 1
                        rt.pending_down_frames = 0
                        if rt.pending_up_frames >= up_frames:
                            rt.locked_guests = median_count
                            rt.peak_guests = max(rt.peak_guests, rt.locked_guests)
                            rt.pending_up_frames = 0
                    elif median_count < rt.locked_guests:
                        rt.pending_down_frames += 1
                        rt.pending_up_frames = 0
                        if rt.pending_down_frames >= down_frames:
                            rt.locked_guests = max(1, median_count)
                            rt.pending_down_frames = 0
                    else:
                        rt.pending_up_frames = 0
                        rt.pending_down_frames = 0
            else:
                rt.empty_frames += 1
                rt.present_frames = max(0, rt.present_frames - 1)

                # Transition: OCCUPIED -> empty (check cropped tabletop for dishes)
                if rt.state == "OCCUPIED" and rt.empty_frames >= free_frames:
                    dwell = max(0.0, video_time_sec - (rt.occupied_since_sec or video_time_sec))
                    if dwell >= 2.0:
                        self.db.log_visit(
                            video_id=self.video_id,
                            table_id=tid,
                            table_name=rt.zone.name,
                            started_at=rt.occupied_since_sec or 0.0,
                            ended_at=video_time_sec,
                            dwell_seconds=dwell,
                            peak_guests=max(1, rt.peak_guests),
                            waiter_visits=rt.waiter_visits,
                            service_wait_seconds=None,
                            items={},
                        )

                    needs_cleaning = False
                    found_dishes: List[str] = []
                    if settings.enable_bussing_check and cleanliness_checker is not None:
                        needs_cleaning, found_dishes = cleanliness_checker(
                            frame, top_poly_norm, settings.bussing_conf
                        )
                        rt.last_clean_check_sec = video_time_sec

                    rt.state = "NEEDS_BUSSING" if needs_cleaning else "AVAILABLE"
                    rt.bussing_reason = found_dishes
                    rt.clean_confirm_streak = 0
                    rt.locked_guests = 0
                    rt.occupied_since_sec = None
                    rt.recent_counts.clear()
                    rt.pending_up_frames = 0
                    rt.pending_down_frames = 0

                    ev_msg = (
                        f"{rt.zone.name} vacated — needs cleaning ({len(found_dishes)} item(s) left)"
                        if rt.state == "NEEDS_BUSSING"
                        else f"{rt.zone.name} vacated and clean (dwell {int(dwell)}s)"
                    )
                    self.db.log_event(
                        self.video_id,
                        "needs_bussing" if rt.state == "NEEDS_BUSSING" else "table_freed",
                        ev_msg,
                        table_id=tid,
                        table_name=rt.zone.name,
                        meta={"dwell_seconds": round(dwell, 1)},
                    )

                # Re-check NEEDS_BUSSING tables every 2.0s to detect when staff clears them
                elif (
                    rt.state == "NEEDS_BUSSING"
                    and settings.enable_bussing_check
                    and cleanliness_checker is not None
                    and (video_time_sec - rt.last_clean_check_sec >= 2.0 or video_time_sec < rt.last_clean_check_sec)
                ):
                    rt.last_clean_check_sec = video_time_sec
                    still_dirty, found_dishes = cleanliness_checker(
                        frame, top_poly_norm, settings.bussing_conf
                    )
                    if still_dirty:
                        rt.bussing_reason = found_dishes
                        rt.clean_confirm_streak = 0
                    else:
                        rt.clean_confirm_streak += 1
                        if rt.clean_confirm_streak >= 2:
                            rt.state = "AVAILABLE"
                            rt.bussing_reason = []
                            rt.clean_confirm_streak = 0
                            self.db.log_event(
                                self.video_id,
                                "table_cleared",
                                f"{rt.zone.name} cleaned and ready for seating",
                                table_id=tid,
                                table_name=rt.zone.name,
                            )
                elif rt.state == "NEEDS_BUSSING" and not settings.enable_bussing_check:
                    rt.state = "AVAILABLE"
                    rt.bussing_reason = []

            # Seat-slot mapping
            if rt.state == "OCCUPIED":
                centers = [
                    ((p["bbox"][0] + p["bbox"][2]) * 0.5, (p["bbox"][1] + p["bbox"][3]) * 0.5)
                    for p in in_zone_seated
                ]
                if centers:
                    rt.taken_seats = assign_seat_slots(centers, top_px, rt.zone.seats)
                elif len(rt.taken_seats) != rt.locked_guests:
                    rt.taken_seats = list(range(min(rt.locked_guests, rt.zone.seats)))
            else:
                rt.taken_seats = []

            dwell_sec = (
                max(0.0, video_time_sec - rt.occupied_since_sec)
                if (rt.state == "OCCUPIED" and rt.occupied_since_sec is not None)
                else 0.0
            )

            table_summaries.append(
                {
                    "id": tid,
                    "name": rt.zone.name,
                    "seats": rt.zone.seats,
                    "shape": rt.zone.shape,
                    "state": rt.state,
                    "guests": rt.locked_guests,
                    "raw_guests": raw_count,
                    "taken_seats": rt.taken_seats,
                    "dwell_seconds": round(dwell_sec, 1),
                    "waiter_visits": rt.waiter_visits,
                    "staff_at_table": rt.staff_at_table,
                    "needs_cleaning": rt.state == "NEEDS_BUSSING",
                    "dishes_remaining": len(rt.bussing_reason),
                    "zone_polygon": rt.zone.zone_polygon,
                    "tabletop_polygon": top_poly_norm,
                }
            )

        # Global KPIs
        total_tables = len(table_summaries)
        occupied_tables = sum(1 for t in table_summaries if t["state"] == "OCCUPIED")
        bussing_tables = sum(1 for t in table_summaries if t["state"] == "NEEDS_BUSSING")
        available_tables = sum(1 for t in table_summaries if t["state"] == "AVAILABLE")
        total_seats = sum(t["seats"] for t in table_summaries)
        seated_in_tables = sum(t["guests"] for t in table_summaries)
        total_seated_guests = seated_in_tables if total_tables > 0 else len(seated_people)
        seat_utilization = (
            round(min(100.0, (seated_in_tables / total_seats) * 100.0), 1)
            if total_seats > 0
            else 0.0
        )
        active_dwells = [t["dwell_seconds"] for t in table_summaries if t["state"] == "OCCUPIED"]
        avg_dwell = round(sum(active_dwells) / len(active_dwells), 1) if active_dwells else 0.0

        # Persist periodic analytics snapshot every 3 seconds of video time
        if video_time_sec - self._last_snapshot_sec >= 3.0 or video_time_sec < self._last_snapshot_sec:
            self._last_snapshot_sec = video_time_sec
            self.db.log_snapshot(
                video_id=self.video_id,
                video_time_sec=video_time_sec,
                occupied_tables=occupied_tables,
                total_tables=total_tables,
                seated_guests=total_seated_guests,
                standing_staff=len(standing_people),
                total_items=0,
                bussing_tables=bussing_tables,
                utilization_pct=seat_utilization,
            )

        return {
            "video_id": self.video_id,
            "video_time_sec": round(video_time_sec, 1),
            "kpis": {
                "total_people_detected": len(people),
                "seated_guests": total_seated_guests,
                "standing_staff": len(standing_people),
                "occupied_tables": occupied_tables,
                "available_tables": available_tables,
                "bussing_tables": bussing_tables,
                "total_tables": total_tables,
                "total_seats": total_seats,
                "seat_utilization_pct": seat_utilization,
                "avg_dwell_seconds": avg_dwell,
            },
            "tables": table_summaries,
        }
