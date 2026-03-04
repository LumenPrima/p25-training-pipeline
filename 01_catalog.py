#!/usr/bin/env python3
"""Build catalog of candidate P25 calls from audio source (API or filesystem).

Two modes:
  --source api        Query tr-engine API for call metadata
  --source filesystem Scan remote filesystem via SSH for audio files + JSON sidecars

Output: manifests/catalog.csv
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter
from pathlib import Path

import requests

from config import add_config_arg, load_config, resolve_config_path

UNIFIED_COLUMNS = [
    "sample_id", "source_type", "filepath", "audio_ext", "tg_tag", "tg_group",
    "duration", "emergency", "encrypted", "county", "site",
]


# ─── API source helpers ─────────────────────────────────────────────────────

def _auth_headers(auth_token):
    """Build auth headers dict if token is set."""
    if auth_token:
        return {"Authorization": f"Bearer {auth_token}"}
    return {}


def api_get(base_url, path, auth_token=""):
    url = f"{base_url}{path}"
    resp = requests.get(url, headers=_auth_headers(auth_token), timeout=60)
    resp.raise_for_status()
    return resp.json()


def api_query(base_url, sql, auth_token=""):
    url = f"{base_url}/query"
    resp = requests.post(url, json={"sql": sql}, headers=_auth_headers(auth_token), timeout=120)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        print(f"  SQL error: {data['error']} -- {data.get('detail', '')}", file=sys.stderr)
        return []
    cols = data["columns"]
    return [dict(zip(cols, row)) for row in data["rows"]]


def search_transcriptions(base_url, query, limit=200, auth_token=""):
    url = f"{base_url}/transcriptions/search"
    try:
        resp = requests.get(url, params={"q": query, "limit": limit},
                            headers=_auth_headers(auth_token), timeout=60)
        resp.raise_for_status()
        return resp.json().get("results", [])
    except Exception as e:
        print(f"  Search for '{query}' failed: {e}", file=sys.stderr)
        return []


def _paginate_calls(base_url, auth_token, params="", page_size=500, max_pages=None):
    """Paginate through GET /calls endpoint. Yields call dicts."""
    offset = 0
    pages = 0
    while True:
        sep = "&" if params else ""
        path = f"/calls?limit={page_size}&offset={offset}{sep}{params}"
        data = api_get(base_url, path, auth_token)
        calls = data.get("calls", [])
        if not calls:
            break
        yield from calls
        offset += len(calls)
        pages += 1
        total = data.get("total", 0)
        if offset >= total:
            break
        if max_pages and pages >= max_pages:
            break


def catalog_from_api(cfg):
    """Build catalog by querying tr-engine API.

    Works in two modes:
    - SQL mode: uses POST /query with SQL (requires write token)
    - REST mode: paginates GET /calls with client-side filtering (read token)
    """
    api = cfg.sources.api
    base_url = api.base_url
    auth_token = getattr(api, "auth_token", "")

    # Try SQL mode first — faster and more flexible
    sql_available = False
    try:
        api_query(base_url, "SELECT 1", auth_token)
        sql_available = True
    except Exception:
        pass

    if sql_available:
        return _catalog_from_api_sql(cfg, auth_token)
    else:
        print("SQL endpoint not available (read-only token), using REST pagination...")
        return _catalog_from_api_rest(cfg, auth_token)


def _catalog_from_api_rest(cfg, auth_token):
    """Build catalog via REST GET /calls pagination with client-side filtering."""
    api = cfg.sources.api
    base_url = api.base_url
    dur_min = cfg.selection.duration_min
    dur_max = cfg.selection.duration_max

    # Get total call count
    data = api_get(base_url, "/calls?limit=1", auth_token)
    total_calls = data.get("total", 0)
    print(f"Total calls in system: {total_calls:,}")

    # Get encryption exclusions
    encrypted_tgids = set()
    try:
        data = api_get(base_url, "/talkgroups/encryption-stats?hours=8760", auth_token)
        for tg in data.get("stats", []):
            if tg.get("encrypted_pct", 0) == 100:
                encrypted_tgids.add(tg["tgid"])
        print(f"Talkgroups excluded (100% encrypted): {len(encrypted_tgids)}")
    except Exception:
        pass

    all_rows = {}

    # Paginate through non-encrypted calls
    print(f"Paginating through calls (encrypted=false)...")
    page_count = 0
    for call in _paginate_calls(base_url, auth_token, "encrypted=false"):
        cid = call.get("call_id")
        dur = call.get("duration", 0)
        if not cid:
            continue
        if dur < dur_min or dur > dur_max:
            continue
        if call.get("tgid") in encrypted_tgids:
            continue
        all_rows[cid] = call
        page_count += 1
        if page_count % 10000 == 0:
            print(f"  {page_count} eligible calls collected...")

    print(f"  Total eligible: {len(all_rows)}")

    # Also fetch emergency calls explicitly (in case they were filtered by duration above)
    print("Fetching emergency calls...")
    emerg_added = 0
    for call in _paginate_calls(base_url, auth_token, "emergency=true"):
        cid = call.get("call_id")
        dur = call.get("duration", 0)
        if cid and dur >= dur_min and dur <= dur_max and cid not in all_rows:
            all_rows[cid] = call
            emerg_added += 1
    print(f"  Emergency calls added: {emerg_added}")

    # Search domain vocabulary via transcription search
    print("Searching for domain vocabulary calls...")
    domain_added = 0
    for term in api.domain_terms:
        results = search_transcriptions(base_url, term, api.domain_term_limit, auth_token)
        for r in results:
            cid = r.get("call_id")
            if cid and cid not in all_rows:
                all_rows[cid] = {
                    "call_id": cid,
                    "tgid": r.get("tgid", ""),
                    "tg_tag": r.get("tg_tag", ""),
                    "tg_group": r.get("tg_group", ""),
                    "duration": r.get("call_duration", 0),
                    "site_short_name": r.get("site_short_name", ""),
                    "emergency": r.get("emergency", False),
                }
                domain_added += 1
        print(f"  '{term}': {len(results)} hits")
    print(f"  Domain vocabulary calls added: {domain_added}")

    # Convert to unified schema
    unified = []
    for cid, r in all_rows.items():
        unified.append({
            "sample_id": str(cid),
            "source_type": "api",
            "filepath": "",
            "audio_ext": "",
            "tg_tag": r.get("tg_tag", ""),
            "tg_group": r.get("tg_group", ""),
            "duration": r.get("duration", 0),
            "emergency": bool(r.get("emergency")),
            "encrypted": False,
            "county": "",
            "site": r.get("site_short_name", ""),
        })

    return unified


def _catalog_from_api_sql(cfg, auth_token):
    """Build catalog via SQL queries (requires write token)."""
    api = cfg.sources.api
    base_url = api.base_url
    base_where = api.base_where

    select_cols = (
        "call_id, tgid, tg_tag, tg_group, tg_alpha_tag, tg_description, "
        "duration, site_short_name, emergency, audio_type, "
        "has_transcription, transcription_text, start_time, call_filename"
    )

    encrypted_tgids = set()
    try:
        data = api_get(base_url, "/talkgroups/encryption-stats?hours=8760", auth_token)
        for tg in data.get("stats", []):
            if tg.get("encrypted_pct", 0) == 100:
                encrypted_tgids.add(tg["tgid"])
        print(f"Talkgroups excluded (100% encrypted): {len(encrypted_tgids)}")
    except Exception:
        pass

    all_rows = {}

    def add_rows(rows, label):
        before = len(all_rows)
        for r in rows:
            cid = r.get("call_id")
            if cid and cid not in all_rows and r.get("tgid") not in encrypted_tgids:
                all_rows[cid] = r
        added = len(all_rows) - before
        print(f"  {label}: {len(rows)} fetched, {added} new (total: {len(all_rows)})")

    sites = api.systems
    limit = api.per_stratum_limit

    print("Sampling by talkgroup category x site...")
    for tag in api.tag_targets:
        tag_escaped = tag.replace("'", "''")
        for site in sites:
            rows = api_query(base_url,
                f"SELECT {select_cols} FROM calls "
                f"WHERE {base_where} AND tg_tag = '{tag_escaped}' "
                f"AND site_short_name = '{site}' "
                f"ORDER BY random() LIMIT {limit}",
                auth_token,
            )
            add_rows(rows, f"{tag}/{site}")
    print()

    print("Sampling emergency calls...")
    rows = api_query(base_url,
        f"SELECT {select_cols} FROM calls "
        f"WHERE {base_where} AND emergency = true "
        f"ORDER BY random() LIMIT {api.emergency_sample}",
        auth_token,
    )
    add_rows(rows, "Emergency")
    print()

    print("Sampling by duration bucket x site...")
    for site in sites:
        for lo, hi, label in [(15, 60, "15-60s"), (2, 5, "2-5s")]:
            rows = api_query(base_url,
                f"SELECT {select_cols} FROM calls "
                f"WHERE {base_where} AND duration BETWEEN {lo} AND {hi} "
                f"AND site_short_name = '{site}' "
                f"ORDER BY random() LIMIT {limit}",
                auth_token,
            )
            add_rows(rows, f"{label}/{site}")
    print()

    print("Searching for domain vocabulary calls...")
    for term in api.domain_terms:
        results = search_transcriptions(base_url, term, api.domain_term_limit, auth_token)
        for r in results:
            cid = r.get("call_id")
            if cid and cid not in all_rows:
                all_rows[cid] = {
                    "call_id": cid,
                    "tgid": r.get("tgid", ""),
                    "tg_tag": r.get("tg_tag", ""),
                    "tg_group": r.get("tg_group", ""),
                    "duration": r.get("call_duration", 0),
                    "site_short_name": r.get("site_short_name", ""),
                    "emergency": r.get("emergency", False),
                }
        print(f"  '{term}': {len(results)} hits")
    print()

    unified = []
    for cid, r in all_rows.items():
        unified.append({
            "sample_id": str(cid),
            "source_type": "api",
            "filepath": r.get("call_filename", ""),
            "audio_ext": "",
            "tg_tag": r.get("tg_tag", ""),
            "tg_group": r.get("tg_group", ""),
            "duration": r.get("duration", 0),
            "emergency": bool(r.get("emergency")),
            "encrypted": False,
            "county": "",
            "site": r.get("site_short_name", ""),
        })

    return unified


# ─── Filesystem source helpers ───────────────────────────────────────────────

def catalog_from_filesystem(cfg):
    """Build catalog by scanning remote filesystem via SSH."""
    fs = cfg.sources.filesystem
    ssh_host = fs.ssh_host
    ssh_user = fs.ssh_user
    audio_root = fs.audio_root
    counties = fs.counties

    output_path = Path(cfg.paths.manifests_dir) / "catalog.csv"

    # Build remote script
    remote_output = "/tmp/catalog_p25.csv"
    remote_script = textwrap.dedent(f'''
#!/usr/bin/env python3
import csv, json, os, sys, time
AUDIO_ROOT = "{audio_root}"
COUNTIES = {counties}
OUTPUT_PATH = "{remote_output}"

def main():
    t0 = time.time()
    rows = []
    errors = 0
    for county in COUNTIES:
        county_dir = os.path.join(AUDIO_ROOT, county)
        if not os.path.isdir(county_dir):
            print(f"  SKIP {{county}}: directory not found", file=sys.stderr)
            continue
        county_count = 0
        for dirpath, dirnames, filenames in os.walk(county_dir):
            for fname in filenames:
                if not fname.endswith(".json") or "-call_" not in fname:
                    continue
                json_path = os.path.join(dirpath, fname)
                stem = fname[:-5]
                audio_ext = audio_path = None
                for ext in [".wav", ".m4a"]:
                    candidate = os.path.join(dirpath, stem + ext)
                    if os.path.exists(candidate):
                        audio_ext = ext
                        audio_path = candidate
                        break
                if not audio_path:
                    continue
                try:
                    with open(json_path) as f:
                        meta = json.load(f)
                except Exception:
                    errors += 1
                    continue
                filesize = os.path.getsize(audio_path)
                if filesize == 0:
                    continue
                rows.append({{
                    "county": county,
                    "filepath": audio_path,
                    "audio_ext": audio_ext,
                    "filesize": filesize,
                    "call_length": meta.get("call_length", 0),
                    "talkgroup": meta.get("talkgroup", ""),
                    "tg_tag": meta.get("talkgroup_tag", ""),
                    "tg_group_tag": meta.get("talkgroup_group_tag", ""),
                    "emergency": 1 if meta.get("emergency", 0) else 0,
                    "encrypted": 1 if meta.get("encrypted", 0) else 0,
                }})
                county_count += 1
        print(f"  {{county}}: {{county_count}} files", file=sys.stderr)
    if not rows:
        print("ERROR: No files found!", file=sys.stderr)
        sys.exit(1)
    fieldnames = ["county", "filepath", "audio_ext", "filesize",
                  "call_length", "talkgroup", "tg_tag", "tg_group_tag",
                  "emergency", "encrypted"]
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    elapsed = time.time() - t0
    print(f"Catalog complete: {{len(rows)}} files in {{elapsed:.0f}}s ({{errors}} JSON errors)",
          file=sys.stderr)

if __name__ == "__main__":
    main()
''').strip()

    # Upload and run remote script
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp:
        tmp.write(remote_script)
        local_script = tmp.name

    print(f"Uploading catalog script to {ssh_host}...")
    try:
        subprocess.run(
            ["scp", local_script, f"{ssh_user}@{ssh_host}:/tmp/catalog_p25.py"],
            check=True, timeout=30,
        )
    finally:
        Path(local_script).unlink()

    print(f"Running catalog on {ssh_host} (scanning {', '.join(counties)})...")
    t0 = time.time()

    result = subprocess.run(
        ["ssh", f"{ssh_user}@{ssh_host}", "python3", "/tmp/catalog_p25.py"],
        capture_output=True, text=True, timeout=600,
    )

    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        print(f"ERROR: Remote script failed (exit code {result.returncode})")
        sys.exit(1)

    print(f"Remote catalog completed in {time.time() - t0:.0f}s")

    # Download result
    temp_csv = Path(cfg.paths.manifests_dir) / "_catalog_raw.csv"
    print("Downloading catalog CSV...")
    subprocess.run(
        ["scp", f"{ssh_user}@{ssh_host}:{remote_output}", str(temp_csv)],
        check=True, timeout=120,
    )

    # Cleanup remote files
    subprocess.run(
        ["ssh", f"{ssh_user}@{ssh_host}", "rm", "-f",
         "/tmp/catalog_p25.py", remote_output],
        timeout=30,
    )

    # Convert to unified schema
    unified = []
    with open(temp_csv) as f:
        for r in csv.DictReader(f):
            stem = Path(r["filepath"]).stem
            county = r["county"]
            unified.append({
                "sample_id": f"{county}__{stem}",
                "source_type": "filesystem",
                "filepath": r["filepath"],
                "audio_ext": r["audio_ext"],
                "tg_tag": r.get("tg_tag", ""),
                "tg_group": r.get("tg_group_tag", ""),
                "duration": float(r.get("call_length", 0)),
                "emergency": r.get("emergency", "0") == "1",
                "encrypted": r.get("encrypted", "0") == "1",
                "county": county,
                "site": "",
            })

    temp_csv.unlink(missing_ok=True)
    return unified


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build catalog of P25 audio candidates")
    add_config_arg(parser)
    parser.add_argument("--source", choices=["api", "filesystem"], required=True,
                        help="Audio source: 'api' (tr-engine) or 'filesystem' (SSH scan)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    catalog_path = Path(cfg.paths.manifests_dir) / "catalog.csv"

    print("=" * 60)
    print(f"Building catalog from {args.source} source")
    print("=" * 60)
    print()

    Path(cfg.paths.manifests_dir).mkdir(parents=True, exist_ok=True)

    if args.source == "api":
        rows = catalog_from_api(cfg)
    else:
        rows = catalog_from_filesystem(cfg)

    # Filter encrypted
    rows = [r for r in rows if not r["encrypted"]]

    # Write
    with open(catalog_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_COLUMNS)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: x["sample_id"]):
            writer.writerow(r)

    # Summary
    tags = Counter(r["tg_tag"] for r in rows)
    total_hours = sum(float(r["duration"]) for r in rows) / 3600
    emergency = sum(1 for r in rows if r["emergency"])

    print(f"\nCatalog summary:")
    print(f"  Total candidates: {len(rows)}")
    print(f"  Total duration: {total_hours:.1f} hours")
    print(f"  Emergency calls: {emergency}")
    print(f"  Top tags: {dict(tags.most_common(10))}")
    print(f"\nOutput: {catalog_path}")


if __name__ == "__main__":
    main()
