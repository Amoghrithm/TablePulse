from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

import cv2

from .database import Database
from .models import EngineSettings, TableZone
from .vision.auto_tables import auto_detect_tables
from .vision.detector import VisionDetector
from .vision.renderer import render_frame
from .vision.tracker import RestaurantTracker


class VideoEngine:
    """Background vision processing thread with play/pause/seek/speed/live-stream support."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.settings: EngineSettings = db.get_settings()
        self.detector = VisionDetector()
        self.tracker: Optional[RestaurantTracker] = None

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.active_video: Optional[Dict[str, Any]] = None
        self.is_playing: bool = False
        self.current_frame_idx: int = 0
        self.total_frames: int = 0
        self.video_fps: float = 30.0
        self.processing_fps: float = 0.0
        self._seek_target: Optional[int] = None
        self._restart_flag: bool = False

        self.latest_jpeg: Optional[bytes] = None
        self.latest_frame_seq: int = 0
        self.latest_telemetry: Dict[str, Any] = self._empty_telemetry()
        self._on_telemetry: Optional[Callable[[Dict[str, Any]], None]] = None

    def set_telemetry_callback(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        self._on_telemetry = cb

    def _empty_telemetry(self) -> Dict[str, Any]:
        return {
            "status": "idle",
            "video": None,
            "playing": False,
            "frame_idx": 0,
            "total_frames": 0,
            "video_time_sec": 0.0,
            "duration_sec": 0.0,
            "processing_fps": 0.0,
            "device": self.detector.device,
            "kpis": {
                "total_people_detected": 0,
                "seated_guests": 0,
                "standing_staff": 0,
                "occupied_tables": 0,
                "available_tables": 0,
                "bussing_tables": 0,
                "total_tables": 0,
                "total_seats": 0,
                "seat_utilization_pct": 0.0,
                "avg_dwell_seconds": 0.0,
            },
            "tables": [],
        }

    def update_settings(self, new_settings: EngineSettings) -> EngineSettings:
        with self._lock:
            self.settings = new_settings
            self.db.save_settings(new_settings)
        return self.settings

    def update_zones(self, video_id: str, zones: List[TableZone]) -> None:
        self.db.save_zones(video_id, zones)
        with self._lock:
            if self.tracker and self.active_video and self.active_video["id"] == video_id:
                self.tracker.set_zones(zones)

    def auto_calibrate(self, video_id: str) -> List[TableZone]:
        video = self.db.get_video(video_id)
        if not video:
            return []
        zones = auto_detect_tables(video["file_path"], self.detector, sample_frames=8)
        if zones:
            self.update_zones(video_id, zones)
            self.db.log_event(
                video_id,
                "auto_calibrate",
                f"AI Auto-Calibration detected {len(zones)} dining table(s)",
            )
        return zones

    def load_video(self, video_id: str, auto_play: bool = True) -> Optional[Dict[str, Any]]:
        video = self.db.get_video(video_id)
        if not video:
            return None

        self.stop()

        with self._lock:
            self.active_video = video
            self.video_fps = float(video.get("fps") or 30.0)
            self.total_frames = int(video.get("frame_count") or 0)
            self.current_frame_idx = 0
            self._seek_target = None
            self._restart_flag = False
            self.is_playing = auto_play

            self.detector.reset_tracker()
            self.tracker = RestaurantTracker(self.db, video_id=video_id, fps=self.video_fps)
            zones = self.db.get_zones(video_id)
            self.tracker.set_zones(zones)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="VisionEngine", daemon=True)
        self._thread.start()
        return video

    def control(self, action: str, value: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            if action == "play":
                self.is_playing = True
            elif action == "pause":
                self.is_playing = False
            elif action == "restart":
                self._restart_flag = True
                self.is_playing = True
            elif action == "seek" and value is not None and self.total_frames > 0:
                target = int(max(0, min(self.total_frames - 1, value * self.video_fps)))
                self._seek_target = target
        return {"ok": True, "playing": self.is_playing}

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 1.0):
        with self._frame_cond:
            if self.latest_frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self.latest_jpeg, self.latest_frame_seq

    def _run_loop(self) -> None:
        video = self.active_video
        if not video:
            return

        source = video["file_path"]
        is_live = video.get("source_type") == "stream"
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            with self._lock:
                self.latest_telemetry = {
                    **self._empty_telemetry(),
                    "status": "error",
                    "error": f"Could not open video source: {source}",
                }
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or video.get("fps") or 30.0)
        if fps <= 0 or fps > 120:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not is_live else 0
        with self._lock:
            self.video_fps = fps
            self.total_frames = total_frames
            if self.tracker:
                self.tracker.fps = fps

        frame_idx = 0
        last_people: List[Dict[str, Any]] = []
        ema_fps = 0.0

        while not self._stop_event.is_set():
            with self._lock:
                settings = self.settings
                playing = self.is_playing
                seek_target = self._seek_target
                self._seek_target = None
                restart = self._restart_flag
                self._restart_flag = False

            if restart and not is_live:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                self.detector.reset_tracker()
                if self.tracker:
                    self.tracker.reset_state()
                last_people = []

            if seek_target is not None and not is_live:
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_target)
                frame_idx = seek_target
                self.detector.reset_tracker()

            if not playing:
                time.sleep(0.05)
                continue

            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                if not is_live and settings.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    self.detector.reset_tracker()
                    if self.tracker:
                        self.tracker.reset_state()
                    continue
                elif is_live:
                    time.sleep(0.2)
                    continue
                else:
                    with self._lock:
                        self.is_playing = False
                    time.sleep(0.1)
                    continue

            # Downscale ultra-high-res 4K footage to max 1280px wide for silky real-time speed
            h, w = frame.shape[:2]
            if w > 1280:
                scale = 1280.0 / w
                frame = cv2.resize(frame, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]

            video_time_sec = (frame_idx / fps) if not is_live else time.time()
            should_infer = (frame_idx % max(1, settings.frame_skip)) == 0

            if should_infer:
                last_people = self.detector.detect_people(frame, settings)

            assert self.tracker is not None
            telem = self.tracker.update(
                frame=frame,
                video_time_sec=video_time_sec,
                people=last_people,
                settings=settings,
                cleanliness_checker=self.detector.check_table_needs_cleaning,
            )

            annotated = render_frame(
                frame=frame,
                people=last_people,
                telemetry=telem,
                settings=settings,
            )

            ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

            dt = max(1e-4, time.perf_counter() - t0)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            full_telem = {
                **telem,
                "status": "running",
                "video": {
                    "id": video["id"],
                    "name": video["name"],
                    "source_type": video.get("source_type", "upload"),
                    "width": w,
                    "height": h,
                },
                "playing": playing,
                "frame_idx": frame_idx,
                "total_frames": total_frames,
                "duration_sec": round(total_frames / fps, 1) if total_frames > 0 else 0.0,
                "processing_fps": round(ema_fps, 1),
                "device": self.detector.device,
            }

            with self._frame_cond:
                self.current_frame_idx = frame_idx
                self.processing_fps = round(ema_fps, 1)
                self.latest_telemetry = full_telem
                if ok_enc:
                    self.latest_jpeg = buf.tobytes()
                    self.latest_frame_seq += 1
                    self._frame_cond.notify_all()

            if self._on_telemetry:
                try:
                    self._on_telemetry(full_telem)
                except Exception:
                    pass

            frame_idx += 1

            # Pace playback according to playback_speed for uploaded videos
            if not is_live:
                target_dt = 1.0 / (fps * max(0.25, settings.playback_speed))
                sleep_time = target_dt - (time.perf_counter() - t0)
                if sleep_time > 0:
                    time.sleep(min(sleep_time, 0.25))

        cap.release()
