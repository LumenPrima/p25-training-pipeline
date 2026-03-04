#!/usr/bin/env python3
"""Pseudo-labeling with a teacher model (ElevenLabs Scribe v2 or local Whisper).

Sends preprocessed audio through the teacher to get transcriptions.
Resume-safe: checks for existing labels and skips completed work.

Input:  manifests/processed.csv
Output: manifests/labels.csv + sidecar JSON files
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from config import add_config_arg, load_config, require_api_key, resolve_config_path
from lib.scribe import quality_check

OUTPUT_COLUMNS = [
    "sample_id", "source_type", "tg_tag", "tg_group", "duration", "emergency",
    "audio_processed_path",
    "scribe_text", "scribe_word_count", "scribe_duration_ratio",
    "scribe_mean_logprob", "scribe_min_logprob",
    "quality_flag",
]


def process_one_scribe(row, api_key, model_id, language_code, quality_cfg):
    """Process a single sample with Scribe v2. Returns (sample_id, out_row, error)."""
    from lib.scribe import save_sidecar, transcribe_file

    sample_id = row["sample_id"]
    audio_path = row["audio_processed_path"]
    duration = float(row.get("duration", 0))

    result_dict, text, word_count, mean_logprob, min_logprob, err = transcribe_file(
        audio_path, api_key, model_id, language_code
    )

    if err:
        return sample_id, None, err

    save_sidecar(result_dict, audio_path)

    duration_ratio = round(word_count / duration, 2) if duration > 0 else 0
    flag = quality_check(
        text, word_count, duration,
        min_words=quality_cfg.min_words,
        max_wps=quality_cfg.max_words_per_sec,
        min_ascii=quality_cfg.min_ascii_ratio,
    )

    out = {
        "sample_id": sample_id,
        "source_type": row.get("source_type", ""),
        "tg_tag": row.get("tg_tag", ""),
        "tg_group": row.get("tg_group", ""),
        "duration": row.get("duration", ""),
        "emergency": row.get("emergency", ""),
        "audio_processed_path": audio_path,
        "scribe_text": text,
        "scribe_word_count": word_count,
        "scribe_duration_ratio": duration_ratio,
        "scribe_mean_logprob": mean_logprob,
        "scribe_min_logprob": min_logprob,
        "quality_flag": flag,
    }
    return sample_id, out, None


def process_one_whisper(row, model_id, device, quality_cfg):
    """Process a single sample with local Whisper. Returns (sample_id, out_row, error)."""
    from lib.whisper_label import save_sidecar, transcribe_file

    sample_id = row["sample_id"]
    audio_path = row["audio_processed_path"]
    duration = float(row.get("duration", 0))

    result_dict, text, word_count, mean_logprob, min_logprob, err = transcribe_file(
        audio_path, model_id, device
    )

    if err:
        return sample_id, None, err

    save_sidecar(result_dict, audio_path)

    duration_ratio = round(word_count / duration, 2) if duration > 0 else 0
    flag = quality_check(
        text, word_count, duration,
        min_words=quality_cfg.min_words,
        max_wps=quality_cfg.max_words_per_sec,
        min_ascii=quality_cfg.min_ascii_ratio,
    )

    out = {
        "sample_id": sample_id,
        "source_type": row.get("source_type", ""),
        "tg_tag": row.get("tg_tag", ""),
        "tg_group": row.get("tg_group", ""),
        "duration": row.get("duration", ""),
        "emergency": row.get("emergency", ""),
        "audio_processed_path": audio_path,
        "scribe_text": text,
        "scribe_word_count": word_count,
        "scribe_duration_ratio": duration_ratio,
        "scribe_mean_logprob": mean_logprob,
        "scribe_min_logprob": min_logprob,
        "quality_flag": flag,
    }
    return sample_id, out, None


def run_scribe(remaining, cfg, quality_cfg):
    """Label with ElevenLabs Scribe v2 (threaded API calls)."""
    api_key = require_api_key(cfg)
    lab_cfg = cfg.labeling
    model_id = lab_cfg.model_id
    language_code = lab_cfg.language_code
    workers = lab_cfg.workers

    total_dur_hrs = sum(float(r.get("duration", 0)) for r in remaining) / 3600
    print(f"Audio to label: {total_dur_hrs:.1f} hours (~${total_dur_hrs * 0.28:.2f} at $0.28/hr)")
    print()

    results = []
    success = 0
    errors = 0
    quality_counts = {"ok": 0, "empty": 0, "too_short": 0, "hallucination": 0, "non_ascii": 0}
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(process_one_scribe, row, api_key, model_id, language_code, quality_cfg): row
            for row in remaining
        }

        for i, future in enumerate(as_completed(futures), 1):
            sample_id, out_row, err = future.result()

            if err:
                errors += 1
                if errors <= 20:
                    print(f"  ERROR {sample_id}: {err}", file=sys.stderr, flush=True)
                if errors > 50 and success == 0:
                    print("Too many errors with no successes. Aborting.", file=sys.stderr)
                    break
            elif out_row:
                success += 1
                quality_counts[out_row["quality_flag"]] += 1
                results.append(out_row)

            if i % 50 == 0 or i == len(remaining):
                elapsed = time.time() - t0
                rate = i / elapsed
                eta = (len(remaining) - i) / rate if rate > 0 else 0
                print(f"  [{i}/{len(remaining)}] "
                      f"ok={success} err={errors} "
                      f"({rate:.2f}/s, ETA {eta/60:.1f}m) "
                      f"quality: {dict(quality_counts)}", flush=True)

    elapsed = time.time() - t0
    print(f"\nScribe labeling complete in {elapsed/60:.1f} minutes")
    print(f"  Success: {success}")
    print(f"  Errors:  {errors}")
    print(f"  Rate:    {success/elapsed:.2f} files/s" if elapsed > 0 else "")
    print(f"  Quality: {dict(quality_counts)}")

    return results


def run_whisper(remaining, cfg, quality_cfg):
    """Label with local Whisper (sequential GPU inference)."""
    lab_cfg = cfg.labeling
    model_id = getattr(lab_cfg, "whisper_model", "openai/whisper-large-v3")
    device = getattr(cfg.evaluation, "device", "cuda:0")

    total_dur_hrs = sum(float(r.get("duration", 0)) for r in remaining) / 3600
    print(f"Audio to label: {total_dur_hrs:.1f} hours (local GPU, no API cost)")
    print()

    results = []
    success = 0
    errors = 0
    quality_counts = {"ok": 0, "empty": 0, "too_short": 0, "hallucination": 0, "non_ascii": 0}
    t0 = time.time()

    for i, row in enumerate(remaining, 1):
        sample_id, out_row, err = process_one_whisper(row, model_id, device, quality_cfg)

        if err:
            errors += 1
            if errors <= 20:
                print(f"  ERROR {sample_id}: {err}", file=sys.stderr, flush=True)
        elif out_row:
            success += 1
            quality_counts[out_row["quality_flag"]] += 1
            results.append(out_row)

        if i % 100 == 0 or i == len(remaining):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(remaining) - i) / rate if rate > 0 else 0
            print(f"  [{i}/{len(remaining)}] "
                  f"ok={success} err={errors} "
                  f"({rate:.1f}/s, ETA {eta/60:.1f}m) "
                  f"quality: {dict(quality_counts)}", flush=True)

    elapsed = time.time() - t0
    print(f"\nWhisper labeling complete in {elapsed/60:.1f} minutes")
    print(f"  Success: {success}")
    print(f"  Errors:  {errors}")
    print(f"  Rate:    {success/elapsed:.1f} files/s" if elapsed > 0 else "")
    print(f"  Quality: {dict(quality_counts)}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Pseudo-labeling with teacher model")
    add_config_arg(parser)
    parser.add_argument("--teacher", choices=["scribe", "whisper"], default="scribe",
                        help="Teacher model: 'scribe' (ElevenLabs API) or 'whisper' (local GPU)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config and count files without running")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    lab_cfg = cfg.labeling
    quality_cfg = lab_cfg.quality

    processed_path = Path(cfg.paths.manifests_dir) / "processed.csv"
    labels_path = Path(cfg.paths.manifests_dir) / "labels.csv"

    teacher_name = args.teacher
    if teacher_name == "scribe":
        teacher_label = f"ElevenLabs Scribe v2 ({lab_cfg.model_id})"
    else:
        whisper_model = getattr(lab_cfg, "whisper_model", "openai/whisper-large-v3")
        teacher_label = f"Local Whisper ({whisper_model})"

    print("=" * 60)
    print(f"Pseudo-labeling with {teacher_label}")
    print("=" * 60)
    print()

    # Load processed manifest
    with open(processed_path) as f:
        rows = list(csv.DictReader(f))
    print(f"Total files: {len(rows)}")

    # Check for resume
    already_done = set()
    if labels_path.exists():
        with open(labels_path) as f:
            for r in csv.DictReader(f):
                already_done.add(r["sample_id"])
        print(f"Already labeled: {len(already_done)}")

    remaining = [r for r in rows if r["sample_id"] not in already_done]
    print(f"Remaining: {len(remaining)}")

    if args.dry_run:
        total_dur_hrs = sum(float(r.get("duration", 0)) for r in remaining) / 3600
        print(f"Audio to label: {total_dur_hrs:.1f} hours")
        if teacher_name == "scribe":
            print(f"Estimated cost: ~${total_dur_hrs * 0.28:.2f}")
        else:
            print("Cost: free (local GPU)")
        print("\nDry run complete. No labeling performed.")
        return

    if not remaining:
        print("Nothing to do.")
        return

    # Run teacher
    if teacher_name == "scribe":
        results = run_scribe(remaining, cfg, quality_cfg)
    else:
        results = run_whisper(remaining, cfg, quality_cfg)

    # Write/append results
    write_header = not labels_path.exists() or len(already_done) == 0
    with open(labels_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        for row in results:
            writer.writerow(row)

    total = len(already_done) + len(results)
    print(f"\nOutput: {labels_path} ({total} total labels)")


if __name__ == "__main__":
    main()
