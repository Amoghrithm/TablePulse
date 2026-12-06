# TablePulse Pro — Restaurant Computer Vision Analytics

Real-time restaurant table occupancy, seated-guest vs. standing-staff classification, and tabletop item detection ("stuff on tables") built with **YOLO26**, **YOLO26-Pose**, **ByteTrack**, **FastAPI**, and **SQLite**.

## Key Features
- **Upload Any Video or Connect Live CCTV (RTSP/HTTP):** Drag-and-drop MP4/MOV/AVI/MKV/WebM videos or stream directly from an IP camera.
- **AI Auto-Calibration + Browser Polygon Editor:** Automatically discovers dining tables and estimates seat capacity from chairs, or draw/edit custom table zones directly on the video frame in your browser.
- **Stuff on Tables Detection (22 COCO Item Classes):** Detects food (`pizza`, `sandwich`, `cake`, `donut`, `fruit`), drinks (`cup`, `bottle`, `wine glass`), tableware (`bowl`, `fork`, `knife`, `spoon`), and personal items (`laptop`, `cell phone`, `backpack`, `handbag`, `book`).
- **3-State Table Lifecycle:** `AVAILABLE` → `OCCUPIED` → `NEEDS_BUSSING` (when dishes/drinks remain after guests vacate) → `AVAILABLE`.
- **Pose-Filtered Staff Exclusion & Anti-Flicker Locking:** Uses shoulder–hip–knee pose ratios to ignore standing waiters and asymmetric time-window buffering so headcounts never flicker.
- **Analytics, Heatmap & CSV Export:** Live WebSocket telemetry, spatial guest heatmap, completed visit history, Chart.js trends, and one-click CSV export.

## Quick Start
```bash
cd ~/Omega/amul
chmod +x run.sh
./run.sh
```
Open **http://localhost:8020** in your browser.
