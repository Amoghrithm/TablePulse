/* TablePulse Pro — Frontend Controller */
const state = {
  videos: [],
  activeVideoId: null,
  settings: {},
  telemetry: null,
  ws: null,
  isSeeking: false,
  // Zone Editor
  editorImage: null,
  zones: [],
  draftPoints: [],
  // Charts
  trendChart: null,
  utilChart: null,
};

const $ = (id) => document.getElementById(id);

function toast(msg) {
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = msg;
  $('toastStack').appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

/* ==================== NAVIGATION ==================== */
document.querySelectorAll('.nav-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-tab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    const tab = btn.dataset.tab;
    $(`tab-${tab}`).classList.add('active');
    if (tab === 'zones') loadZoneEditor();
    if (tab === 'analytics') loadAnalytics();
  });
});

/* ==================== WEBSOCKET TELEMETRY ==================== */
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  state.ws = ws;

  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      state.telemetry = data;
      renderTelemetry(data);
    } catch (e) {
      console.error('Telemetry parse error', e);
    }
  };

  ws.onclose = () => {
    setTimeout(connectWS, 1500);
  };
}

function renderTelemetry(t) {
  if (!t) return;
  const pill = $('statusPill');
  const statusText = $('statusText');

  const fpsStr = Number(t.processing_fps ?? 0).toFixed(1);

  if (t.status === 'running' && t.video) {
    pill.className = 'status-pill status-live';
    statusText.textContent = t.playing ? `Live · ${fpsStr} fps` : 'Paused';
    $('activeVideoTitle').textContent = t.video.name;
    $('emptyVideoState').classList.add('hidden');

    const img = $('mjpegFeed');
    if (img.classList.contains('hidden')) {
      img.classList.remove('hidden');
      img.src = `/api/stream/mjpeg?t=${Date.now()}`;
    }

    $('playPauseBtn').textContent = t.playing ? 'Pause' : 'Play';
    $('videoTimeLabel').textContent = `${fmtTime(t.video_time_sec)} / ${fmtTime(t.duration_sec)}`;

    if (!state.isSeeking && t.duration_sec > 0) {
      $('seekSlider').max = t.duration_sec;
      $('seekSlider').value = Math.min(t.duration_sec, t.video_time_sec);
    }
  } else {
    pill.className = 'status-pill status-idle';
    statusText.textContent = 'Idle';
  }

  // KPIs
  const k = t.kpis || {};
  $('kpiGuests').textContent = k.seated_guests ?? 0;
  $('kpiStaff').textContent = `${k.standing_staff ?? 0} staff standing`;
  $('kpiTables').textContent = `${k.occupied_tables ?? 0} / ${k.total_tables ?? 0}`;
  $('kpiUtil').textContent = `${k.seat_utilization_pct ?? 0}% seats`;
  $('kpiUtilBar').style.width = `${Math.min(100, k.seat_utilization_pct ?? 0)}%`;
  $('kpiBussingCount').textContent = k.bussing_tables ?? 0;
  $('kpiAvailable').textContent = `${k.available_tables ?? 0} ready`;
  $('kpiDwell').textContent = fmtTime(k.avg_dwell_seconds ?? 0);
  $('kpiFps').textContent = `${fpsStr} fps`;
  $('kpiDevice').textContent = `Compute: ${(t.device || 'cpu').toUpperCase()} · ${k.total_people_detected ?? 0} total people`;

  // Floor Plan Tiles
  const grid = $('floorGrid');
  const tables = t.tables || [];
  if (!tables.length) {
    grid.innerHTML = `<div class="empty-mini">No table zones configured. Click <strong>Auto-Detect Tables</strong> or open <strong>Zone Editor</strong>.</div>`;
  } else {
    grid.innerHTML = tables
      .map((tb) => {
        const badgeLabel =
          tb.state === 'OCCUPIED'
            ? `${tb.guests} Seated`
            : tb.state === 'NEEDS_BUSSING'
            ? 'Needs Cleaning'
            : 'Free';
        const dots = Array.from({ length: tb.seats }, (_, i) => {
          const taken = (tb.taken_seats || []).includes(i);
          return `<span class="seat-dot ${taken ? 'taken' : ''}" title="Seat ${i + 1}"></span>`;
        }).join('');
        return `
          <div class="table-tile state-${tb.state}">
            <div class="tile-top">
              <span class="tile-name">${tb.name}</span>
              <span class="tile-badge badge-${tb.state}">${badgeLabel}</span>
            </div>
            <div class="seat-dots">${dots}</div>
            <div class="tile-meta">
              <span>${tb.state === 'OCCUPIED' ? fmtTime(tb.dwell_seconds) : '--:--'}</span>
              <span>Staff: ${tb.waiter_visits || 0}</span>
            </div>
          </div>
        `;
      })
      .join('');
  }
}

/* ==================== VIDEOS & UPLOAD ==================== */
async function loadVideos() {
  const res = await fetch('/api/videos');
  const data = await res.json();
  state.videos = data.videos || [];
  state.activeVideoId = data.active_video_id;

  const sel = $('videoSelect');
  if (!state.videos.length) {
    sel.innerHTML = `<option value="">No video loaded</option>`;
    return;
  }
  sel.innerHTML = state.videos
    .map(
      (v) =>
        `<option value="${v.id}" ${v.id === state.activeVideoId ? 'selected' : ''}>${v.name} (${v.zone_count} tables)</option>`
    )
    .join('');
}

$('videoSelect').addEventListener('change', async (e) => {
  const vid = e.target.value;
  if (!vid) return;
  await fetch(`/api/videos/${vid}/select`, { method: 'POST' });
  state.activeVideoId = vid;
  $('mjpegFeed').src = `/api/stream/mjpeg?t=${Date.now()}`;
  toast('Switched active video source');
});

function openUploadModal() {
  $('uploadModal').classList.remove('hidden');
}
function closeUploadModal() {
  $('uploadModal').classList.add('hidden');
  $('uploadProgress').classList.add('hidden');
}

$('openUploadBtn').addEventListener('click', openUploadModal);
$('emptyUploadBtn').addEventListener('click', openUploadModal);
$('closeUploadBtn').addEventListener('click', closeUploadModal);

document.querySelectorAll('.modal-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.modal-tab').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const target = btn.dataset.mtab;
    $('mtab-file').classList.toggle('hidden', target !== 'file');
    $('mtab-stream').classList.toggle('hidden', target !== 'stream');
  });
});

const dropZone = $('dropZone');
const fileInput = $('fileInput');
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
});

async function handleFileUpload(file) {
  const autoCal = $('autoCalibCheck').checked;
  $('uploadProgress').classList.remove('hidden');
  $('uploadProgressText').textContent = autoCal
    ? `Uploading ${file.name} & auto-detecting dining tables...`
    : `Uploading ${file.name}...`;

  const fd = new FormData();
  fd.append('file', file);

  try {
    const res = await fetch(`/api/videos/upload?auto_calibrate=${autoCal}`, {
      method: 'POST',
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Upload failed');
    }
    const data = await res.json();
    state.activeVideoId = data.video.id;
    await loadVideos();
    $('mjpegFeed').classList.remove('hidden');
    $('mjpegFeed').src = `/api/stream/mjpeg?t=${Date.now()}`;
    closeUploadModal();
    toast(`Loaded "${data.video.name}" · Auto-detected ${data.auto_zones_count} table(s)`);
  } catch (err) {
    toast(`Error: ${err.message}`);
    $('uploadProgress').classList.add('hidden');
  }
}

$('connectStreamBtn').addEventListener('click', async () => {
  const url = $('streamUrlInput').value.trim();
  const name = $('streamNameInput').value.trim() || 'Live CCTV Stream';
  if (!url) return toast('Enter an RTSP or HTTP stream URL');
  const res = await fetch('/api/videos/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url, name }),
  });
  if (res.ok) {
    const data = await res.json();
    state.activeVideoId = data.video.id;
    await loadVideos();
    $('mjpegFeed').classList.remove('hidden');
    $('mjpegFeed').src = `/api/stream/mjpeg?t=${Date.now()}`;
    closeUploadModal();
    toast(`Connected to ${name}`);
  }
});

/* ==================== PLAYBACK & HUD CONTROLS ==================== */
async function sendControl(action, value = null) {
  await fetch('/api/control', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, value }),
  });
}

$('playPauseBtn').addEventListener('click', () => {
  const isPlaying = state.telemetry?.playing;
  sendControl(isPlaying ? 'pause' : 'play');
});
$('restartBtn').addEventListener('click', () => sendControl('restart'));

$('seekSlider').addEventListener('input', () => { state.isSeeking = true; });
$('seekSlider').addEventListener('change', (e) => {
  sendControl('seek', parseFloat(e.target.value));
  state.isSeeking = false;
});

$('speedSelect').addEventListener('change', async (e) => {
  state.settings.playback_speed = parseFloat(e.target.value);
  await pushSettings();
});

$('quickAutoCalibBtn').addEventListener('click', async () => {
  if (!state.activeVideoId) return toast('Upload a video first');
  toast('Scanning video frames for dining tables...');
  const res = await fetch(`/api/videos/${state.activeVideoId}/auto-tables`, { method: 'POST' });
  const data = await res.json();
  await loadVideos();
  toast(`AI Auto-Calibration found ${data.count} table(s)`);
});

/* ==================== SETTINGS ==================== */
const HUD_MAP = {
  hudBoxes: 'show_boxes',
  hudZones: 'show_zones',
  hudPose: 'show_pose',
  hudLabels: 'show_labels',
};

const RANGE_IDS = [
  'person_conf',
  'bussing_conf',
  'standing_ratio',
  'duplicate_iou',
  'occupy_seconds',
  'free_seconds',
  'count_up_seconds',
  'count_down_seconds',
  'frame_skip',
];

const CHECK_IDS = [
  'enable_standing_filter',
  'enable_bussing_check',
  'enable_tracking',
  'loop_video',
];

async function loadSettings() {
  const res = await fetch('/api/settings');
  state.settings = await res.json();

  for (const [elId, key] of Object.entries(HUD_MAP)) {
    const el = $(elId);
    if (el) el.checked = !!state.settings[key];
  }
  $('speedSelect').value = String(state.settings.playback_speed || 1);

  for (const key of RANGE_IDS) {
    const el = $(`set_${key}`);
    if (el && state.settings[key] !== undefined) {
      el.value = state.settings[key];
      updateRangeLabel(key, el.value);
    }
  }
  for (const key of CHECK_IDS) {
    const el = $(`set_${key}`);
    if (el) el.checked = !!state.settings[key];
  }
}

function updateRangeLabel(key, val) {
  const lbl = $(`val_${key}`);
  if (!lbl) return;
  lbl.textContent = key.includes('seconds') ? `${val}s` : val;
}

RANGE_IDS.forEach((key) => {
  const el = $(`set_${key}`);
  if (el) {
    el.addEventListener('input', () => updateRangeLabel(key, el.value));
  }
});

Object.entries(HUD_MAP).forEach(([elId, key]) => {
  const el = $(elId);
  if (el) {
    el.addEventListener('change', async () => {
      state.settings[key] = el.checked;
      await pushSettings();
    });
  }
});

async function pushSettings() {
  const res = await fetch('/api/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(state.settings),
  });
  state.settings = await res.json();
}

$('saveSettingsBtn').addEventListener('click', async () => {
  for (const key of RANGE_IDS) {
    const el = $(`set_${key}`);
    if (el) state.settings[key] = key === 'frame_skip' ? parseInt(el.value, 10) : parseFloat(el.value);
  }
  for (const key of CHECK_IDS) {
    const el = $(`set_${key}`);
    if (el) state.settings[key] = el.checked;
  }
  await pushSettings();
  toast('Engine settings saved & applied live');
});

/* ==================== ZONE EDITOR CANVAS ==================== */
const canvas = $('zoneCanvas');
const ctx = canvas.getContext('2d');

async function loadZoneEditor() {
  if (!state.activeVideoId) {
    $('canvasHint').textContent = 'Upload a video first to calibrate table zones.';
    return;
  }
  const zRes = await fetch(`/api/videos/${state.activeVideoId}/zones`);
  const zData = await zRes.json();
  state.zones = zData.zones || [];
  state.draftPoints = [];

  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    state.editorImage = img;
    canvas.width = img.naturalWidth || 1280;
    canvas.height = img.naturalHeight || 720;
    drawEditor();
  };
  img.src = `/api/videos/${state.activeVideoId}/frame?t=${Date.now()}`;
  renderZoneList();
}

function drawEditor() {
  if (!ctx || !canvas.width) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.editorImage) {
    ctx.drawImage(state.editorImage, 0, 0, canvas.width, canvas.height);
  }

  // Existing zones
  state.zones.forEach((z) => {
    const poly = z.zone_polygon;
    if (!poly || poly.length < 3) return;
    ctx.beginPath();
    poly.forEach(([nx, ny], i) => {
      const x = nx * canvas.width;
      const y = ny * canvas.height;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.fillStyle = 'rgba(0, 71, 169, 0.28)';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#0047A9';
    ctx.stroke();

    const cx = (poly.reduce((a, p) => a + p[0], 0) / poly.length) * canvas.width;
    const cy = (poly.reduce((a, p) => a + p[1], 0) / poly.length) * canvas.height;
    ctx.fillStyle = '#0047A9';
    ctx.fillRect(cx - 48, cy - 15, 96, 26);
    ctx.fillStyle = '#FFFFFF';
    ctx.font = 'bold 14px Instrument Sans, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${z.name} (${z.seats}p)`, cx, cy + 3);
  });

  // Draft polygon
  if (state.draftPoints.length) {
    ctx.beginPath();
    state.draftPoints.forEach(([nx, ny], i) => {
      const x = nx * canvas.width;
      const y = ny * canvas.height;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 3;
    ctx.stroke();

    state.draftPoints.forEach(([nx, ny]) => {
      ctx.beginPath();
      ctx.arc(nx * canvas.width, ny * canvas.height, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#F59E0B';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2;
      ctx.stroke();
    });
  }

  $('finishPolyBtn').disabled = state.draftPoints.length < 3;
  $('undoPtBtn').disabled = state.draftPoints.length === 0;
}

canvas.addEventListener('click', (e) => {
  if (!state.editorImage) return;
  const rect = canvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  state.draftPoints.push([Number(nx.toFixed(4)), Number(ny.toFixed(4))]);
  drawEditor();
});

$('undoPtBtn').addEventListener('click', () => {
  state.draftPoints.pop();
  drawEditor();
});

$('finishPolyBtn').addEventListener('click', () => {
  if (state.draftPoints.length < 3) return;
  const idx = state.zones.length + 1;
  state.zones.push({
    id: `T${Date.now().toString().slice(-4)}`,
    name: `Table ${idx}`,
    seats: 4,
    shape: 'rect',
    zone_polygon: [...state.draftPoints],
    tabletop_polygon: [...state.draftPoints],
  });
  state.draftPoints = [];
  drawEditor();
  renderZoneList();
});

$('clearZonesBtn').addEventListener('click', () => {
  state.zones = [];
  state.draftPoints = [];
  drawEditor();
  renderZoneList();
});

$('autoDetectBtn').addEventListener('click', async () => {
  if (!state.activeVideoId) return toast('Upload a video first');
  toast('Running AI dining table detection...');
  const res = await fetch(`/api/videos/${state.activeVideoId}/auto-tables`, { method: 'POST' });
  const data = await res.json();
  state.zones = data.zones || [];
  state.draftPoints = [];
  drawEditor();
  renderZoneList();
  await loadVideos();
  toast(`Auto-detected ${data.count} table(s)`);
});

$('saveZonesBtn').addEventListener('click', async () => {
  if (!state.activeVideoId) return toast('Upload a video first');
  const res = await fetch(`/api/videos/${state.activeVideoId}/zones`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ zones: state.zones }),
  });
  if (res.ok) {
    await loadVideos();
    toast(`Saved ${state.zones.length} table zone(s) to live engine`);
  }
});

function renderZoneList() {
  $('zoneCountLabel').textContent = state.zones.length;
  const list = $('zoneList');
  if (!state.zones.length) {
    list.innerHTML = `<div class="empty-mini">No zones yet. Click AI Auto-Detect or draw polygons on the frame.</div>`;
    return;
  }
  list.innerHTML = state.zones
    .map(
      (z, idx) => `
      <div class="zone-item">
        <div class="zone-item-row">
          <input type="text" value="${z.name}" data-idx="${idx}" data-field="name" style="flex:1" />
          <input type="number" min="1" max="20" value="${z.seats}" data-idx="${idx}" data-field="seats" style="width:68px" title="Seats" />
          <button class="btn btn-ghost btn-sm" data-del="${idx}">Remove</button>
        </div>
      </div>
    `
    )
    .join('');

  list.querySelectorAll('input').forEach((inp) => {
    inp.addEventListener('change', () => {
      const i = Number(inp.dataset.idx);
      const field = inp.dataset.field;
      state.zones[i][field] = field === 'seats' ? Math.max(1, parseInt(inp.value, 10) || 4) : inp.value;
      drawEditor();
    });
  });

  list.querySelectorAll('[data-del]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.zones.splice(Number(btn.dataset.del), 1);
      drawEditor();
      renderZoneList();
    });
  });
}

/* ==================== ANALYTICS & CHARTS ==================== */
async function loadAnalytics() {
  const qs = state.activeVideoId ? `?video_id=${state.activeVideoId}` : '';
  const res = await fetch(`/api/analytics/history${qs}`);
  const data = await res.json();

  const visits = data.visits || [];
  const events = data.events || [];
  const snapshots = data.snapshots || [];

  $('visitsCountLabel').textContent = `${visits.length} visits`;
  $('eventsCountLabel').textContent = `${events.length} events`;

  // Visits Table
  const tbody = $('visitsTableBody');
  if (!visits.length) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">No completed table visits recorded yet.</td></tr>`;
  } else {
    tbody.innerHTML = visits
      .map(
        (v) => `
        <tr>
          <td><strong>${v.table_name}</strong></td>
          <td>${v.peak_guests}</td>
          <td class="mono-muted">${fmtTime(v.dwell_seconds)}</td>
          <td>${v.waiter_visits}</td>
        </tr>
      `
      )
      .join('');
  }

  // Events Feed
  const feed = $('eventsFeed');
  if (!events.length) {
    feed.innerHTML = `<div class="empty-mini">No activity events logged yet.</div>`;
  } else {
    feed.innerHTML = events
      .map(
        (ev) => `
        <div class="event-row ev-${ev.event_type}">
          <div>${ev.message}</div>
          <span class="event-time">${new Date(ev.created_at * 1000).toLocaleTimeString()}</span>
        </div>
      `
      )
      .join('');
  }

  // Trend Chart (Guests & Occupied Tables)
  const trendCtx = $('trendChart').getContext('2d');
  if (state.trendChart) state.trendChart.destroy();
  state.trendChart = new Chart(trendCtx, {
    type: 'line',
    data: {
      labels: snapshots.map((s) => fmtTime(s.video_time_sec)),
      datasets: [
        {
          label: 'Seated Guests',
          data: snapshots.map((s) => s.seated_guests),
          borderColor: '#0047A9',
          backgroundColor: 'rgba(0, 71, 169, 0.12)',
          fill: true,
          tension: 0.35,
        },
        {
          label: 'Occupied Tables',
          data: snapshots.map((s) => s.occupied_tables),
          borderColor: '#15803D',
          backgroundColor: 'transparent',
          tension: 0.35,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom' } },
      scales: { y: { beginAtZero: true } },
    },
  });

  // Utilization % Chart
  const utilCtx = $('utilChart').getContext('2d');
  if (state.utilChart) state.utilChart.destroy();
  state.utilChart = new Chart(utilCtx, {
    type: 'line',
    data: {
      labels: snapshots.map((s) => fmtTime(s.video_time_sec)),
      datasets: [
        {
          label: 'Seat Utilization (%)',
          data: snapshots.map((s) => s.utilization_pct),
          borderColor: '#D97706',
          backgroundColor: 'rgba(217, 119, 6, 0.12)',
          fill: true,
          tension: 0.35,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 100 } },
    },
  });
}

$('refreshAnalyticsBtn').addEventListener('click', loadAnalytics);
$('clearHistoryBtn').addEventListener('click', async () => {
  await fetch('/api/analytics/history', { method: 'DELETE' });
  toast('Analytics history cleared');
  loadAnalytics();
});

/* ==================== BOOTSTRAP ==================== */
(async function init() {
  await loadSettings();
  await loadVideos();
  connectWS();
})();
