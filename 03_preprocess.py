#!/usr/bin/env python3
"""Download (if remote) and preprocess audio files through sox pipeline.

Two phases:
  1. Download: API GET or SCP from remote host
  2. Preprocess: sox pipeline (resample, bandpass, notch, normalize)

Input:  manifests/selected.csv
Output: audio/raw/, audio/processed/, manifests/processed.csv

Flags: --download-only, --process-only
"""

import argparse
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count
from pathlib import Path

import requests

from config import add_config_arg, load_config, resolve_config_path
from lib.audio import process_one

# Content-type to extension mapping
CT_EXT = {
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
}


def download_api(sample_id, base_url, raw_dir, auth_token=""):
    """Download audio via tr-engine API. Returns (filepath, error)."""
    for ext in CT_EXT.values():
        existing = raw_dir / f"{sample_id}{ext}"
        if existing.exists() and existing.stat().st_size > 0:
            return str(existing), None

    url = f"{base_url}/calls/{sample_id}/audio"
    try:
        headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if ct == "application/json":
            body = resp.json()
            return None, body.get("error", "unknown JSON response")
        ext = CT_EXT.get(ct, ".m4a")
        filepath = raw_dir / f"{sample_id}{ext}"
        with open(filepath, "wb") as f:
            f.write(resp.content)
        return str(filepath), None
    except requests.HTTPError as e:
        return None, f"HTTP {e.response.status_code}"
    except (requests.RequestException, TimeoutError) as e:
        return None, str(e)


def download_scp(sample_id, remote_filepath, raw_dir, ext, ssh_user, ssh_host):
    """Download audio via SCP. Returns (filepath, error)."""
    local_path = raw_dir / f"{sample_id}{ext}"
    if local_path.exists() and local_path.stat().st_size > 0:
        return str(local_path), None

    try:
        subprocess.run(
            ["scp", "-q", f"{ssh_user}@{ssh_host}:{remote_filepath}", str(local_path)],
            capture_output=True, timeout=60, check=True,
        )
        if local_path.exists() and local_path.stat().st_size > 0:
            return str(local_path), None
        return None, "empty file"
    except subprocess.CalledProcessError as e:
        return None, e.stderr.decode()[:100] if e.stderr else str(e)
    except Exception as e:
        return None, str(e)[:100]


def phase_download(rows, cfg):
    """Download all audio files."""
    raw_dir = Path(cfg.paths.audio_raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    api_rows = [r for r in rows if r["source_type"] == "api"]
    fs_rows = [r for r in rows if r["source_type"] == "filesystem"]

    downloaded = 0
    errors = 0

    # API downloads (sequential, like original)
    if api_rows:
        base_url = cfg.sources.api.base_url
        auth_token = getattr(cfg.sources.api, "auth_token", "")
        print(f"Downloading {len(api_rows)} files from API...")
        t0 = time.time()
        for i, r in enumerate(api_rows):
            sid = r["sample_id"]
            filepath, err = download_api(sid, base_url, raw_dir, auth_token)
            if filepath:
                r["audio_raw_path"] = filepath
                downloaded += 1
            elif err:
                errors += 1
                if errors <= 10:
                    print(f"  ERROR {sid}: {err}", file=sys.stderr)

            if (i + 1) % 500 == 0 or (i + 1) == len(api_rows):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"  [{i+1}/{len(api_rows)}] ok={downloaded} err={errors} ({rate:.0f}/s)")

    # Filesystem downloads (parallel SCP)
    if fs_rows:
        fs = cfg.sources.filesystem
        scp_workers = cfg.preprocessing.scp_workers
        print(f"\nDownloading {len(fs_rows)} files via SCP ({scp_workers} workers)...")
        t0 = time.time()
        scp_downloaded = 0
        scp_errors = 0

        def scp_one(row):
            sid = row["sample_id"]
            ext = row.get("audio_ext", ".wav")
            filepath = row["filepath"]
            return sid, *download_scp(sid, filepath, raw_dir, ext, fs.ssh_user, fs.ssh_host)

        with ThreadPoolExecutor(max_workers=scp_workers) as pool:
            for i, (sid, filepath, err) in enumerate(pool.map(scp_one, fs_rows)):
                row = fs_rows[i]
                if filepath:
                    row["audio_raw_path"] = filepath
                    scp_downloaded += 1
                    downloaded += 1
                else:
                    scp_errors += 1
                    errors += 1
                    if scp_errors <= 10:
                        print(f"  ERROR {sid}: {err}", file=sys.stderr)

                if (i + 1) % 500 == 0 or (i + 1) == len(fs_rows):
                    elapsed = time.time() - t0
                    rate = (i + 1) / elapsed if elapsed > 0 else 0
                    print(f"  [{i+1}/{len(fs_rows)}] ok={scp_downloaded} err={scp_errors} ({rate:.1f}/s)")

    print(f"\nDownload complete: {downloaded} ok, {errors} errors")
    return [r for r in rows if r.get("audio_raw_path")]


def _process_wrapper(args):
    """Wrapper for multiprocessing pool."""
    sid, raw_path, proc_dir, sox_effects = args
    return process_one(sid, raw_path, proc_dir, sox_effects)


def phase_preprocess(rows, cfg):
    """Preprocess all downloaded audio through sox."""
    proc_dir = Path(cfg.paths.audio_processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    sox_effects = cfg.preprocessing.sox_effects
    workers = min(cpu_count(), cfg.preprocessing.workers)

    jobs = [(r["sample_id"], r["audio_raw_path"], str(proc_dir), sox_effects) for r in rows]
    print(f"\nPreprocessing {len(jobs)} files ({workers} workers)...")

    already = sum(1 for sid, _, _, _ in jobs if (proc_dir / f"{sid}.wav").exists())
    print(f"Already processed: {already}")

    success = 0
    errors = 0
    error_list = []
    t0 = time.time()

    with Pool(workers) as pool:
        for i, (sid, out_path, err) in enumerate(pool.imap_unordered(_process_wrapper, jobs)):
            if out_path:
                success += 1
            else:
                errors += 1
                error_list.append((sid, err))
                if errors <= 10:
                    print(f"  ERROR {sid}: {err}", file=sys.stderr)

            if (i + 1) % 1000 == 0 or (i + 1) == len(jobs):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"  [{i+1}/{len(jobs)}] ok={success} err={errors} ({rate:.0f}/s)")

    elapsed = time.time() - t0
    total_bytes = sum(f.stat().st_size for f in proc_dir.iterdir() if f.suffix == ".wav")

    print(f"\nPreprocessing complete in {elapsed:.0f}s")
    print(f"  Success: {success}")
    print(f"  Errors:  {errors}")
    print(f"  Output size: {total_bytes / 1e9:.2f} GB")

    # Update rows with processed paths
    for r in rows:
        out = proc_dir / f"{r['sample_id']}.wav"
        if out.exists():
            r["audio_processed_path"] = str(out)

    if error_list:
        err_path = Path(cfg.paths.manifests_dir) / "preprocess_errors.txt"
        with open(err_path, "w") as f:
            for sid, err in error_list:
                f.write(f"{sid}\t{err}\n")
        print(f"Error log: {err_path}")

    return [r for r in rows if r.get("audio_processed_path")]


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess audio")
    add_config_arg(parser)
    parser.add_argument("--download-only", action="store_true",
                        help="Only download, skip preprocessing")
    parser.add_argument("--process-only", action="store_true",
                        help="Only preprocess, skip downloading (assumes raw audio exists)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    selected_path = Path(cfg.paths.manifests_dir) / "selected.csv"
    processed_path = Path(cfg.paths.manifests_dir) / "processed.csv"

    print("=" * 60)
    print("Download and preprocess audio")
    print("=" * 60)
    print()

    # Load selected manifest
    with open(selected_path) as f:
        rows = list(csv.DictReader(f))
    print(f"Selected samples: {len(rows)}")

    if not args.process_only:
        rows = phase_download(rows, cfg)
        print(f"Downloaded: {len(rows)} files")

    if args.process_only:
        # Reconstruct audio_raw_path for process-only mode
        raw_dir = Path(cfg.paths.audio_raw_dir)
        for r in rows:
            sid = r["sample_id"]
            for ext in (".wav", ".m4a", ".mp3", ".ogg"):
                p = raw_dir / f"{sid}{ext}"
                if p.exists():
                    r["audio_raw_path"] = str(p)
                    break
        rows = [r for r in rows if r.get("audio_raw_path")]

    if not args.download_only:
        rows = phase_preprocess(rows, cfg)
        print(f"Processed: {len(rows)} files")

    # Write processed manifest
    if rows:
        fieldnames = list(rows[0].keys())
        with open(processed_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nProcessed manifest: {processed_path} ({len(rows)} samples)")


if __name__ == "__main__":
    main()
