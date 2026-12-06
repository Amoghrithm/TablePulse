from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import EngineSettings, TableZone

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "tablepulse.db"


class Database:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'upload',
                    file_path TEXT NOT NULL,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    fps REAL DEFAULT 30.0,
                    duration_sec REAL DEFAULT 0.0,
                    frame_count INTEGER DEFAULT 0,
                    thumbnail_path TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS table_zones (
                    video_id TEXT PRIMARY KEY,
                    zones_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS visits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    table_id TEXT NOT NULL,
                    table_name TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    ended_at REAL NOT NULL,
                    dwell_seconds REAL NOT NULL,
                    peak_guests INTEGER NOT NULL,
                    waiter_visits INTEGER DEFAULT 0,
                    service_wait_seconds REAL,
                    items_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    table_id TEXT,
                    table_name TEXT,
                    message TEXT NOT NULL,
                    meta_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    video_time_sec REAL NOT NULL,
                    occupied_tables INTEGER NOT NULL,
                    total_tables INTEGER NOT NULL,
                    seated_guests INTEGER NOT NULL,
                    standing_staff INTEGER NOT NULL,
                    total_items INTEGER NOT NULL,
                    bussing_tables INTEGER NOT NULL,
                    utilization_pct REAL NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )

    # --- Videos ---
    def save_video(self, video: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO videos
                (id, name, source_type, file_path, width, height, fps, duration_sec, frame_count, thumbnail_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video["id"],
                    video["name"],
                    video.get("source_type", "upload"),
                    video["file_path"],
                    video.get("width", 0),
                    video.get("height", 0),
                    video.get("fps", 30.0),
                    video.get("duration_sec", 0.0),
                    video.get("frame_count", 0),
                    video.get("thumbnail_path"),
                    video.get("created_at", time.time()),
                ),
            )

    def list_videos(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM videos ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_video(self, video_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE id = ?", (video_id,)
            ).fetchone()
            return dict(row) if row else None

    def delete_video(self, video_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
            conn.execute("DELETE FROM table_zones WHERE video_id = ?", (video_id,))

    # --- Table Zones ---
    def save_zones(self, video_id: str, zones: List[TableZone]) -> None:
        payload = json.dumps([z.model_dump() for z in zones])
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO table_zones (video_id, zones_json, updated_at) VALUES (?, ?, ?)",
                (video_id, payload, time.time()),
            )

    def get_zones(self, video_id: str) -> List[TableZone]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT zones_json FROM table_zones WHERE video_id = ?", (video_id,)
            ).fetchone()
            if not row:
                return []
            raw = json.loads(row["zones_json"])
            return [TableZone(**z) for z in raw]

    # --- Visits ---
    def log_visit(
        self,
        video_id: str,
        table_id: str,
        table_name: str,
        started_at: float,
        ended_at: float,
        dwell_seconds: float,
        peak_guests: int,
        waiter_visits: int,
        service_wait_seconds: Optional[float],
        items: Dict[str, int],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO visits
                (video_id, table_id, table_name, started_at, ended_at, dwell_seconds,
                 peak_guests, waiter_visits, service_wait_seconds, items_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    table_id,
                    table_name,
                    started_at,
                    ended_at,
                    round(dwell_seconds, 1),
                    peak_guests,
                    waiter_visits,
                    round(service_wait_seconds, 1) if service_wait_seconds is not None else None,
                    json.dumps(items),
                    time.time(),
                ),
            )

    def list_visits(self, video_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM visits WHERE video_id = ? ORDER BY created_at DESC LIMIT ?",
                    (video_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM visits ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["items"] = json.loads(d.pop("items_json") or "{}")
                out.append(d)
            return out

    # --- Events ---
    def log_event(
        self,
        video_id: str,
        event_type: str,
        message: str,
        table_id: Optional[str] = None,
        table_name: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO activity_events
                (video_id, event_type, table_id, table_name, message, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    event_type,
                    table_id,
                    table_name,
                    message,
                    json.dumps(meta or {}),
                    time.time(),
                ),
            )

    def list_events(self, video_id: Optional[str] = None, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM activity_events WHERE video_id = ? ORDER BY created_at DESC LIMIT ?",
                    (video_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM activity_events ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["meta"] = json.loads(d.pop("meta_json") or "{}")
                out.append(d)
            return out

    # --- Snapshots ---
    def log_snapshot(
        self,
        video_id: str,
        video_time_sec: float,
        occupied_tables: int,
        total_tables: int,
        seated_guests: int,
        standing_staff: int,
        total_items: int,
        bussing_tables: int,
        utilization_pct: float,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO snapshots
                (video_id, video_time_sec, occupied_tables, total_tables, seated_guests,
                 standing_staff, total_items, bussing_tables, utilization_pct, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    round(video_time_sec, 1),
                    occupied_tables,
                    total_tables,
                    seated_guests,
                    standing_staff,
                    total_items,
                    bussing_tables,
                    round(utilization_pct, 1),
                    time.time(),
                ),
            )

    def list_snapshots(self, video_id: Optional[str] = None, limit: int = 120) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM snapshots WHERE video_id = ? ORDER BY created_at DESC LIMIT ?",
                    (video_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM snapshots ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return list(reversed([dict(r) for r in rows]))

    def clear_history(self, video_id: Optional[str] = None) -> None:
        with self._lock, self._connect() as conn:
            if video_id:
                conn.execute("DELETE FROM visits WHERE video_id = ?", (video_id,))
                conn.execute("DELETE FROM activity_events WHERE video_id = ?", (video_id,))
                conn.execute("DELETE FROM snapshots WHERE video_id = ?", (video_id,))
            else:
                conn.execute("DELETE FROM visits")
                conn.execute("DELETE FROM activity_events")
                conn.execute("DELETE FROM snapshots")

    # --- Settings ---
    def save_settings(self, settings: EngineSettings) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value_json) VALUES ('engine', ?)",
                (settings.model_dump_json(),),
            )

    def get_settings(self) -> EngineSettings:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = 'engine'"
            ).fetchone()
            if not row:
                return EngineSettings()
            return EngineSettings(**json.loads(row["value_json"]))

    # --- Export ---
    def export_visits_csv(self, video_id: Optional[str] = None) -> str:
        visits = self.list_visits(video_id=video_id, limit=1000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Visit ID",
                "Video ID",
                "Table",
                "Dwell (s)",
                "Peak Guests",
                "Waiter Visits",
                "Service Wait (s)",
                "Items Detected",
                "Timestamp",
            ]
        )
        for v in visits:
            items_str = "; ".join(f"{k}:{cnt}" for k, cnt in v["items"].items())
            writer.writerow(
                [
                    v["id"],
                    v["video_id"],
                    v["table_name"],
                    v["dwell_seconds"],
                    v["peak_guests"],
                    v["waiter_visits"],
                    v["service_wait_seconds"] if v["service_wait_seconds"] is not None else "",
                    items_str,
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(v["created_at"])),
                ]
            )
        return buf.getvalue()
