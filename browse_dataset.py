#!/usr/bin/env python3
"""
Web UI to browse, sort, filter, and correct the P25 training dataset.

Features:
  - Filter by source, county, talkgroup, duration, quality flag
  - Sort by confidence (logprob), duration, alphabetical
  - Inline editing of transcriptions with save
  - Audio playback
  - Corrections saved to manifests/corrections.json

Usage: python browse_dataset.py [--config config.yaml] [--port 8888]
"""

import argparse
import csv
import json
import mimetypes
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from config import add_config_arg, load_config, resolve_config_path

PORT = 8888

# Global state
DATA = []
DATA_INDEX = {}  # sample_id -> index in DATA
CORRECTIONS = {}  # sample_id -> corrected_text
VERIFIED = {}  # sample_id -> True
_lock = threading.Lock()
CORRECTIONS_PATH = None
VERIFIED_PATH = None


def load_corrections():
    global CORRECTIONS
    if CORRECTIONS_PATH and CORRECTIONS_PATH.exists():
        with open(CORRECTIONS_PATH) as f:
            CORRECTIONS = json.load(f)
        print(f"  Loaded {len(CORRECTIONS)} corrections")


def load_verified():
    global VERIFIED
    if VERIFIED_PATH and VERIFIED_PATH.exists():
        with open(VERIFIED_PATH) as f:
            VERIFIED = json.load(f)
        print(f"  Loaded {len(VERIFIED)} verified")


def save_corrections():
    if CORRECTIONS_PATH:
        with open(CORRECTIONS_PATH, "w") as f:
            json.dump(CORRECTIONS, f, indent=2)


def save_verified():
    if VERIFIED_PATH:
        with open(VERIFIED_PATH, "w") as f:
            json.dump(VERIFIED, f, indent=2)


def load_data(labels_csv):
    global DATA, DATA_INDEX
    with open(labels_csv) as f:
        DATA = list(csv.DictReader(f))
    for i, r in enumerate(DATA):
        r["duration"] = float(r["duration"]) if r.get("duration") else 0
        r["scribe_mean_logprob"] = float(r["scribe_mean_logprob"]) if r.get("scribe_mean_logprob") else 0.0
        r["scribe_min_logprob"] = float(r["scribe_min_logprob"]) if r.get("scribe_min_logprob") else 0.0
        DATA_INDEX[r.get("sample_id", "")] = i
    load_corrections()
    load_verified()
    print(f"Loaded {len(DATA)} samples from {labels_csv}")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>P25 Dataset Browser</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0d1117; color: #c9d1d9; padding: 16px; }
  h1 { font-size: 20px; margin-bottom: 4px; color: #58a6ff; }
  .subtitle { color: #8b949e; font-size: 12px; margin-bottom: 12px; }
  .stats { color: #8b949e; font-size: 13px; margin-bottom: 8px; }
  .controls { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; align-items: center; }
  .controls select, .controls input {
    background: #161b22; border: 1px solid #30363d; color: #c9d1d9;
    padding: 5px 8px; border-radius: 6px; font-size: 12px;
  }
  .controls input[type=text] { width: 220px; }
  .controls button {
    background: #238636; border: none; color: #fff; padding: 5px 12px;
    border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .controls button:hover { background: #2ea043; }
  .controls button.nav { background: #30363d; }
  .controls button.nav:hover { background: #484f58; }
  .controls button.nav:disabled { opacity: 0.4; cursor: default; }
  .controls label { font-size: 12px; color: #8b949e; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { background: #161b22; position: sticky; top: 0; text-align: left;
       padding: 6px 8px; border-bottom: 2px solid #30363d; color: #8b949e;
       font-weight: 600; cursor: pointer; user-select: none; white-space: nowrap; }
  th:hover { color: #c9d1d9; }
  td { padding: 6px 8px; border-bottom: 1px solid #21262d; vertical-align: middle; }
  tr:hover td { background: #161b22; }
  tr.corrected td { border-left: 3px solid #3fb950; }
  .text-cell { max-width: 450px; word-wrap: break-word; position: relative; }
  .text-cell .edit-btn {
    display: none; position: absolute; right: 2px; top: 2px;
    background: #30363d; border: none; color: #8b949e; padding: 2px 6px;
    border-radius: 4px; cursor: pointer; font-size: 11px;
  }
  .text-cell:hover .edit-btn { display: inline-block; }
  .text-cell .edit-btn:hover { background: #484f58; color: #c9d1d9; }
  .edit-area { width: 100%; min-height: 50px; background: #0d1117; border: 1px solid #58a6ff;
    color: #c9d1d9; padding: 4px 6px; font-size: 12px; font-family: inherit;
    border-radius: 4px; resize: vertical; }
  .edit-actions { margin-top: 4px; display: flex; gap: 4px; }
  .edit-actions button { font-size: 11px; padding: 3px 8px; border: none; border-radius: 4px; cursor: pointer; }
  .edit-actions .save-btn { background: #238636; color: #fff; }
  .edit-actions .save-btn:hover { background: #2ea043; }
  .edit-actions .cancel-btn { background: #30363d; color: #c9d1d9; }
  .edit-actions .cancel-btn:hover { background: #484f58; }
  .edit-actions .revert-btn { background: #5a1e1e; color: #f85149; }
  .edit-actions .revert-btn:hover { background: #7a2e2e; }
  .verify-btn {
    display: none; position: absolute; right: 42px; top: 2px;
    background: #0d2847; border: none; color: #58a6ff; padding: 2px 6px;
    border-radius: 4px; cursor: pointer; font-size: 11px;
  }
  .text-cell:hover .verify-btn { display: inline-block; }
  .verify-btn:hover { background: #1a3a5c; }
  .tag { display: inline-block; background: #1f2937; padding: 2px 5px;
         border-radius: 4px; font-size: 10px; color: #7ee787; }
  .tag.emergency { background: #3d1f1f; color: #f85149; }
  .tag.api { background: #1c2d4a; color: #58a6ff; }
  .tag.filesystem { background: #2a1f3d; color: #bc8cff; }
  .tag.corrected { background: #1a3a1a; color: #3fb950; }
  .tag.verified { background: #0d2847; color: #58a6ff; }
  .tag.low-conf { background: #3d2e1f; color: #d29922; }
  tr.verified-row td { border-left: 3px solid #58a6ff; }
  audio { height: 26px; width: 200px; }
  .page-info { color: #8b949e; font-size: 12px; padding: 0 6px; }
  .dur { color: #8b949e; }
  .logprob { font-family: 'SF Mono', 'Consolas', monospace; font-size: 11px; }
  .logprob.bad { color: #f85149; }
  .logprob.ok { color: #d29922; }
  .logprob.good { color: #3fb950; }
  .toast {
    position: fixed; bottom: 20px; right: 20px; background: #238636; color: #fff;
    padding: 10px 16px; border-radius: 8px; font-size: 13px;
    opacity: 0; transition: opacity 0.3s; pointer-events: none; z-index: 100;
  }
  .toast.show { opacity: 1; }
  .correction-stats { color: #3fb950; font-size: 12px; margin-left: 12px; }
</style>
</head>
<body>
<h1>P25 Dataset Browser</h1>
<div class="subtitle">Click any transcription to edit. Corrections saved to corrections.json</div>
<div class="stats" id="stats"></div>
<div class="controls">
  <input type="text" id="search" placeholder="Search text...">
  <select id="source"><option value="">All sources</option></select>
  <select id="tg_tag"><option value="">All talkgroups</option></select>
  <select id="duration">
    <option value="">All durations</option>
    <option value="0-5">0-5s</option>
    <option value="5-15">5-15s</option>
    <option value="15-60">15-60s</option>
  </select>
  <select id="emergency">
    <option value="">All calls</option>
    <option value="True">Emergency only</option>
    <option value="False">Non-emergency</option>
  </select>
  <select id="quality">
    <option value="">All quality</option>
    <option value="ok">ok</option>
    <option value="corrected">corrected</option>
    <option value="verified">verified</option>
    <option value="unreviewed">unreviewed</option>
  </select>
  <select id="sort">
    <option value="default">Default order</option>
    <option value="conf_asc">Confidence (lowest first)</option>
    <option value="conf_desc">Confidence (highest first)</option>
    <option value="dur_asc">Duration (shortest)</option>
    <option value="dur_desc">Duration (longest)</option>
    <option value="text_asc">Text (A-Z)</option>
  </select>
  <button onclick="applyFilters()">Apply</button>
  <button class="nav" id="prevBtn" onclick="prevPage()">Prev</button>
  <span class="page-info" id="pageInfo"></span>
  <button class="nav" id="nextBtn" onclick="nextPage()">Next</button>
  <span class="correction-stats" id="correctionStats"></span>
</div>
<table>
<thead>
<tr>
  <th onclick="sortBy('index')">#</th>
  <th>Src</th>
  <th onclick="sortBy('tg_tag')">TG Tag</th>
  <th onclick="sortBy('duration')">Dur</th>
  <th onclick="sortBy('confidence')">Conf</th>
  <th>Transcription</th>
  <th>Audio</th>
</tr>
</thead>
<tbody id="tbody"></tbody>
</table>
<div class="toast" id="toast"></div>

<script>
const PAGE_SIZE = 50;
let allData = [];
let corrections = {};
let verified = {};
let filtered = [];
let page = 0;
let editingId = null;

async function init() {
  const r = await fetch('/api/data');
  const j = await r.json();
  allData = j.data;
  corrections = j.corrections || {};
  verified = j.verified || {};

  const sources = [...new Set(allData.map(d => d.source_type))].sort();
  const tags = [...new Set(allData.map(d => d.tg_tag))].filter(Boolean).sort();
  populateSelect('source', sources);
  populateSelect('tg_tag', tags);
  updateStats();
  applyFilters();

  document.getElementById('search').addEventListener('keyup', e => {
    if (e.key === 'Enter') applyFilters();
  });
}

function populateSelect(id, values) {
  const sel = document.getElementById(id);
  values.forEach(v => { const o = document.createElement('option'); o.value = v; o.text = v; sel.add(o); });
}

function updateStats() {
  const corrCount = Object.keys(corrections).length;
  const verCount = Object.keys(verified).length;
  const parts = [];
  if (corrCount > 0) parts.push(`${corrCount} corrected`);
  if (verCount > 0) parts.push(`${verCount} verified`);
  document.getElementById('correctionStats').textContent = parts.join(', ');
}

function isVerified(d) { return verified[d.sample_id] === true; }
function getDisplayText(d) { return corrections[d.sample_id] !== undefined ? corrections[d.sample_id] : d.scribe_text; }
function isCorrected(d) { return corrections[d.sample_id] !== undefined; }

function confClass(v) {
  if (v >= -0.3) return 'good';
  if (v >= -0.8) return 'ok';
  return 'bad';
}

function applyFilters() {
  const search = document.getElementById('search').value.toLowerCase();
  const source = document.getElementById('source').value;
  const tag = document.getElementById('tg_tag').value;
  const dur = document.getElementById('duration').value;
  const emerg = document.getElementById('emergency').value;
  const quality = document.getElementById('quality').value;
  const sortMode = document.getElementById('sort').value;

  filtered = allData.filter(d => {
    const text = getDisplayText(d).toLowerCase();
    if (search && !text.includes(search)) return false;
    if (source && d.source_type !== source) return false;
    if (tag && d.tg_tag !== tag) return false;
    if (emerg && d.emergency !== emerg) return false;
    if (dur) {
      const [lo, hi] = dur.split('-').map(Number);
      if (d.duration < lo || d.duration > hi) return false;
    }
    if (quality === 'corrected' && !isCorrected(d)) return false;
    if (quality === 'verified' && !isVerified(d)) return false;
    if (quality === 'unreviewed' && (isCorrected(d) || isVerified(d))) return false;
    if (quality === 'ok' && d.quality_flag !== 'ok') return false;
    return true;
  });

  if (sortMode === 'conf_asc') filtered.sort((a, b) => a.mean_logprob - b.mean_logprob);
  else if (sortMode === 'conf_desc') filtered.sort((a, b) => b.mean_logprob - a.mean_logprob);
  else if (sortMode === 'dur_asc') filtered.sort((a, b) => a.duration - b.duration);
  else if (sortMode === 'dur_desc') filtered.sort((a, b) => b.duration - a.duration);
  else if (sortMode === 'text_asc') filtered.sort((a, b) => getDisplayText(a).localeCompare(getDisplayText(b)));

  page = 0;
  document.getElementById('stats').textContent = `${filtered.length} of ${allData.length} samples`;
  render();
}

function sortBy(field) {
  const sel = document.getElementById('sort');
  if (field === 'confidence') sel.value = sel.value === 'conf_asc' ? 'conf_desc' : 'conf_asc';
  else if (field === 'duration') sel.value = sel.value === 'dur_asc' ? 'dur_desc' : 'dur_asc';
  else if (field === 'tg_tag') sel.value = 'text_asc';
  else sel.value = 'default';
  applyFilters();
}

function render() {
  const start = page * PAGE_SIZE;
  const slice = filtered.slice(start, start + PAGE_SIZE);
  const tbody = document.getElementById('tbody');
  tbody.innerHTML = '';

  slice.forEach((d, i) => {
    const tr = document.createElement('tr');
    const corrected = isCorrected(d);
    const ver = isVerified(d);
    if (corrected) tr.className = 'corrected';
    else if (ver) tr.className = 'verified-row';

    const srcClass = 'tag ' + d.source_type;
    const srcLabel = d.source_type === 'filesystem' ? 'fs' : d.source_type;
    const emTag = d.emergency === 'True' ? ' <span class="tag emergency">EMR</span>' : '';
    const corrTag = corrected ? ' <span class="tag corrected">edited</span>' : '';
    const verTag = ver ? ' <span class="tag verified">verified</span>' : '';
    const audioUrl = '/audio/' + encodeURIComponent(d.audio_path);
    const displayText = getDisplayText(d);
    const confVal = d.mean_logprob;
    const cc = confClass(confVal);
    const globalIdx = start + i + 1;
    const sid = d.sample_id;
    const showVerifyBtn = !corrected && !ver;

    tr.innerHTML = `
      <td>${globalIdx}</td>
      <td><span class="${srcClass}">${srcLabel}</span></td>
      <td style="max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"
          title="${escHtml(d.tg_tag)}">${d.tg_tag || '-'}${emTag}</td>
      <td class="dur">${d.duration.toFixed(1)}s</td>
      <td class="logprob ${cc}" title="mean: ${confVal.toFixed(3)}, min: ${d.min_logprob.toFixed(3)}">${confVal.toFixed(2)}</td>
      <td class="text-cell" id="cell-${sid}">
        <span class="text-display" id="text-${sid}">${escHtml(displayText)}</span>${corrTag}${verTag}
        ${showVerifyBtn ? `<button class="verify-btn" onclick="toggleVerify('${sid}')">&#10003;</button>` : ''}
        <button class="edit-btn" onclick="startEdit('${sid}')">edit</button>
      </td>
      <td><audio controls preload="none" src="${audioUrl}"></audio></td>
    `;
    tbody.appendChild(tr);
  });

  const totalPages = Math.ceil(filtered.length / PAGE_SIZE);
  document.getElementById('pageInfo').textContent = `${page + 1}/${totalPages || 1}`;
  document.getElementById('prevBtn').disabled = page === 0;
  document.getElementById('nextBtn').disabled = start + PAGE_SIZE >= filtered.length;
}

function startEdit(sid) {
  if (editingId) cancelEdit(editingId);
  editingId = sid;
  const cell = document.getElementById('cell-' + sid);
  const d = allData.find(x => x.sample_id === sid);
  const currentText = getDisplayText(d);
  const originalText = d.scribe_text;
  const hasCorrection = corrections[sid] !== undefined;

  cell.innerHTML = `
    <textarea class="edit-area" id="edit-${sid}">${escHtml(currentText)}</textarea>
    <div class="edit-actions">
      <button class="save-btn" onclick="saveEdit('${sid}')">Save</button>
      <button class="cancel-btn" onclick="cancelEdit('${sid}')">Cancel</button>
      ${hasCorrection ? `<button class="revert-btn" onclick="revertEdit('${sid}')">Revert to original</button>` : ''}
    </div>
    <div style="color:#8b949e;font-size:10px;margin-top:2px">Original: ${escHtml(originalText)}</div>
  `;
  const ta = document.getElementById('edit-' + sid);
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); saveEdit(sid); }
    if (e.key === 'Escape') { cancelEdit(sid); }
  });
}

async function saveEdit(sid) {
  const ta = document.getElementById('edit-' + sid);
  const newText = ta.value.trim();
  const d = allData.find(x => x.sample_id === sid);
  if (newText === d.scribe_text) { delete corrections[sid]; }
  else { corrections[sid] = newText; }
  await fetch('/api/correction', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sample_id: sid, text: newText, original: d.scribe_text})
  });
  editingId = null;
  updateStats();
  render();
  showToast('Correction saved');
}

function cancelEdit(sid) { editingId = null; render(); }

async function revertEdit(sid) {
  delete corrections[sid];
  await fetch('/api/correction', {
    method: 'DELETE', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sample_id: sid})
  });
  editingId = null;
  updateStats();
  render();
  showToast('Reverted to original');
}

async function toggleVerify(sid) {
  if (verified[sid]) {
    delete verified[sid];
    await fetch('/api/verify', {
      method: 'DELETE', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sample_id: sid})
    });
    showToast('Verification removed');
  } else {
    verified[sid] = true;
    await fetch('/api/verify', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sample_id: sid})
    });
    showToast('Marked as verified');
  }
  updateStats();
  render();
}

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2000);
}

function prevPage() { if (page > 0) { page--; render(); window.scrollTo(0, 0); } }
function nextPage() { if ((page + 1) * PAGE_SIZE < filtered.length) { page++; render(); window.scrollTo(0, 0); } }
function escHtml(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

init();
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/" or path == "/index.html":
            self._serve_html()
        elif path == "/api/data":
            self._serve_data()
        elif path.startswith("/audio/"):
            self._serve_audio(path)
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/correction":
            self._save_correction()
        elif parsed.path == "/api/verify":
            self._save_verify()
        else:
            self.send_error(404)

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/correction":
            self._delete_correction()
        elif parsed.path == "/api/verify":
            self._delete_verify()
        else:
            self.send_error(404)

    def _serve_html(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode())

    def _serve_data(self):
        out = []
        for r in DATA:
            out.append({
                "sample_id": r.get("sample_id", ""),
                "source_type": r.get("source_type", ""),
                "tg_tag": r.get("tg_tag", ""),
                "duration": r["duration"],
                "emergency": r.get("emergency", "False"),
                "scribe_text": r.get("scribe_text", ""),
                "audio_path": r.get("audio_processed_path", ""),
                "quality_flag": r.get("quality_flag", ""),
                "mean_logprob": r.get("scribe_mean_logprob", 0.0),
                "min_logprob": r.get("scribe_min_logprob", 0.0),
            })
        payload = json.dumps({"data": out, "corrections": CORRECTIONS, "verified": VERIFIED}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _save_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        sid = body["sample_id"]
        text = body["text"]
        original = body.get("original", "")
        with _lock:
            if text == original:
                CORRECTIONS.pop(sid, None)
            else:
                CORRECTIONS[sid] = text
            save_corrections()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def _delete_correction(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        sid = body["sample_id"]
        with _lock:
            CORRECTIONS.pop(sid, None)
            save_corrections()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def _save_verify(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        sid = body["sample_id"]
        with _lock:
            VERIFIED[sid] = True
            save_verified()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def _delete_verify(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        sid = body["sample_id"]
        with _lock:
            VERIFIED.pop(sid, None)
            save_verified()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def _serve_audio(self, path):
        audio_path = urllib.parse.unquote(path[7:])
        fpath = Path(audio_path)
        if not fpath.exists():
            self.send_error(404, f"Audio file not found: {audio_path}")
            return
        mime = mimetypes.guess_type(str(fpath))[0] or "audio/wav"
        size = fpath.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(fpath, "rb") as f:
            self.wfile.write(f.read())


def main():
    parser = argparse.ArgumentParser(description="Browse and correct P25 training dataset")
    add_config_arg(parser)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--labels", default=None,
                        help="Path to labels CSV (default: manifests/labels.csv from config)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    manifests_dir = Path(cfg.paths.manifests_dir)

    global CORRECTIONS_PATH, VERIFIED_PATH
    CORRECTIONS_PATH = manifests_dir / "corrections.json"
    VERIFIED_PATH = manifests_dir / "verified.json"

    labels_csv = Path(args.labels) if args.labels else manifests_dir / "labels.csv"
    if not labels_csv.exists():
        print(f"ERROR: Labels file not found: {labels_csv}")
        print("Run 04_label.py first.")
        return

    load_data(labels_csv)
    server = HTTPServer(("0.0.0.0", args.port), Handler)
    print(f"\nDataset browser running at http://localhost:{args.port}")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
