from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .database import DATA_DIR, Database
from .engine import VideoEngine
from .models import ControlRequest, EngineSettings, StreamSourceRequest, TableZonesPayload

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
UPLOADS_DIR = DATA_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

db = Database()
engine = VideoEngine(db)


class ConnectionManager:
    def __init__(self) -> None:
        self.clients: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    def broadcast_threadsafe(self, payload: Dict[str, Any]) -> None:
        if not self.clients or self._loop is None:
            return
        text = json.dumps(payload)
        asyncio.run_coroutine_threadsafe(self._broadcast(text), self._loop)

    async def _broadcast(self, text: str) -> None:
        dead: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


ws_manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    ws_manager.bind_loop(loop)
    engine.set_telemetry_callback(ws_manager.broadcast_threadsafe)

    # Auto-load most recent uploaded video if available
    videos = db.list_videos()
    if videos:
        first = videos[0]
        if first.get("source_type") == "stream" or Path(first["file_path"]).exists():
            engine.load_video(first["id"], auto_play=True)
    yield
    engine.stop()


app = FastAPI(title="TablePulse Pro — Restaurant Vision Analytics", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _probe_video(file_path: Path, thumb_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Unsupported or unreadable video file.")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0 or fps > 120:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round(frame_count / fps, 1) if frame_count > 0 else 0.0

    # Grab a clean representative frame (~15% into clip) for calibration & thumbnail
    target_idx = min(max(0, int(frame_count * 0.15)), max(0, frame_count - 1))
    if target_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    if ok and frame is not None:
        if frame.shape[1] > 1280:
            scale = 1280.0 / frame.shape[1]
            frame = cv2.resize(frame, (1280, int(frame.shape[0] * scale)))
        cv2.imwrite(str(thumb_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    cap.release()

    return {
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_sec": duration_sec,
    }


# --- Videos & Uploads ---
@app.get("/api/videos")
def list_videos():
    videos = db.list_videos()
    active_id = engine.active_video["id"] if engine.active_video else None
    for v in videos:
        v["active"] = v["id"] == active_id
        v["zone_count"] = len(db.get_zones(v["id"]))
    return {"videos": videos, "active_video_id": active_id}


@app.post("/api/videos/upload")
async def upload_video(file: UploadFile = File(...), auto_calibrate: bool = True):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")

    video_id = uuid.uuid4().hex[:10]
    safe_name = Path(file.filename or f"video_{video_id}.mp4").name
    dest_path = UPLOADS_DIR / f"{video_id}{ext}"
    thumb_path = UPLOADS_DIR / f"{video_id}_frame.jpg"

    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    meta = _probe_video(dest_path, thumb_path)
    record = {
        "id": video_id,
        "name": safe_name,
        "source_type": "upload",
        "file_path": str(dest_path),
        "thumbnail_path": str(thumb_path) if thumb_path.exists() else None,
        "created_at": time.time(),
        **meta,
    }
    db.save_video(record)

    zones = []
    if auto_calibrate:
        zones = engine.auto_calibrate(video_id)

    engine.load_video(video_id, auto_play=True)
    return {
        "video": record,
        "auto_zones_count": len(zones),
        "zones": [z.model_dump() for z in zones],
    }


@app.post("/api/videos/stream")
def connect_stream(req: StreamSourceRequest):
    video_id = f"cam_{uuid.uuid4().hex[:8]}"
    record = {
        "id": video_id,
        "name": req.name or "Live CCTV Stream",
        "source_type": "stream",
        "file_path": req.url.strip(),
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "duration_sec": 0.0,
        "frame_count": 0,
        "thumbnail_path": None,
        "created_at": time.time(),
    }
    db.save_video(record)
    engine.load_video(video_id, auto_play=True)
    return {"video": record}


@app.post("/api/videos/{video_id}/select")
def select_video(video_id: str):
    video = engine.load_video(video_id, auto_play=True)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    return {"video": video, "zones": [z.model_dump() for z in db.get_zones(video_id)]}


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str):
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if engine.active_video and engine.active_video["id"] == video_id:
        engine.stop()
        engine.active_video = None
    if video.get("source_type") == "upload":
        p = Path(video["file_path"])
        if p.exists():
            p.unlink(missing_ok=True)
        if video.get("thumbnail_path"):
            Path(video["thumbnail_path"]).unlink(missing_ok=True)
    db.delete_video(video_id)
    return {"ok": True}


@app.get("/api/videos/{video_id}/frame")
def get_video_frame(video_id: str):
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    thumb = video.get("thumbnail_path")
    if thumb and Path(thumb).exists():
        return FileResponse(thumb, media_type="image/jpeg")
    if engine.latest_jpeg:
        return Response(content=engine.latest_jpeg, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No frame available yet")


# --- Zones & Auto-Calibration ---
@app.get("/api/videos/{video_id}/zones")
def get_zones(video_id: str):
    return {"zones": [z.model_dump() for z in db.get_zones(video_id)]}


@app.put("/api/videos/{video_id}/zones")
def save_zones(video_id: str, payload: TableZonesPayload):
    engine.update_zones(video_id, payload.zones)
    return {"ok": True, "count": len(payload.zones)}


@app.post("/api/videos/{video_id}/auto-tables")
def run_auto_tables(video_id: str):
    zones = engine.auto_calibrate(video_id)
    return {"zones": [z.model_dump() for z in zones], "count": len(zones)}


# --- Controls & Settings ---
@app.post("/api/control")
def control_engine(req: ControlRequest):
    return engine.control(req.action, req.value)


@app.get("/api/settings")
def get_settings():
    return engine.settings.model_dump()


@app.put("/api/settings")
def update_settings(settings: EngineSettings):
    saved = engine.update_settings(settings)
    return saved.model_dump()


# --- Live Stream & Telemetry ---
@app.get("/api/telemetry")
def get_telemetry():
    return engine.latest_telemetry


@app.get("/api/stream/mjpeg")
def mjpeg_stream():
    def generate():
        last_seq = -1
        while True:
            jpeg, seq = engine.get_latest_jpeg(last_seq=last_seq, timeout=1.0)
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            else:
                time.sleep(0.05)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_text(json.dumps(engine.latest_telemetry))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


# --- Analytics, History & Export ---
@app.get("/api/analytics/history")
def get_history(video_id: Optional[str] = None):
    vid = video_id or (engine.active_video["id"] if engine.active_video else None)
    return {
        "visits": db.list_visits(video_id=vid, limit=100),
        "events": db.list_events(video_id=vid, limit=80),
        "snapshots": db.list_snapshots(video_id=vid, limit=120),
    }


@app.delete("/api/analytics/history")
def clear_history(video_id: Optional[str] = None):
    db.clear_history(video_id=video_id)
    return {"ok": True}


@app.get("/api/analytics/export.csv")
def export_csv(video_id: Optional[str] = None):
    csv_text = db.export_visits_csv(video_id=video_id)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=tablepulse_visits.csv"},
    )


# --- Frontend SPA ---
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
