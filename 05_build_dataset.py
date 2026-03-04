#!/usr/bin/env python3
"""Normalize text, integrate LibriSpeech, and build training dataset.

Three phases:
  1. Text normalization (dispatch words + numbers) via lib/normalize_text.py
  2. LibriSpeech integration (walk train-clean-100, subsample to ratio)
  3. Build dataset (stratified train/test split, HF and/or Qwen3 JSONL format)

Input:  manifests/labels.csv, LibriSpeech dir, optional corrections.json
Output: dataset/ (HF DatasetDict and/or Qwen3 JSONL)
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from config import add_config_arg, load_config, resolve_config_path
from lib.normalize_text import normalize_numbers, set_dispatch_words_path

sys.stdout.reconfigure(line_buffering=True)


def load_labels(labels_path, corrections_path=None):
    """Load labels CSV, filter quality=ok, apply corrections, normalize text."""
    with open(labels_path) as f:
        rows = list(csv.DictReader(f))

    # Filter to quality=ok
    ok_rows = [r for r in rows if r["quality_flag"] == "ok"]
    print(f"  Total labels: {len(rows)}")
    print(f"  Quality=ok: {len(ok_rows)}")

    # Apply human corrections
    corrections = {}
    if corrections_path and Path(corrections_path).exists():
        with open(corrections_path) as f:
            corrections = json.load(f)
    if corrections:
        corrected = 0
        for r in ok_rows:
            if r["sample_id"] in corrections:
                r["scribe_text"] = corrections[r["sample_id"]]
                r["quality_flag"] = "corrected"
                corrected += 1
        print(f"  Human corrections applied: {corrected}")

    # Also include corrected samples that were originally rejected
    rejected = [r for r in rows if r["quality_flag"] != "ok"]
    for r in rejected:
        if r["sample_id"] in corrections:
            r["scribe_text"] = corrections[r["sample_id"]]
            r["quality_flag"] = "corrected"
            ok_rows.append(r)

    # Normalize text
    changed = 0
    for r in ok_rows:
        original = r["scribe_text"]
        normalized = normalize_numbers(original)
        if normalized != original:
            changed += 1
        r["scribe_text"] = normalized

    print(f"  Normalized: {changed}/{len(ok_rows)} labels changed")
    return ok_rows


def load_librispeech(librispeech_path):
    """Load all LibriSpeech train-clean-100 samples."""
    root = Path(librispeech_path)
    if not root.exists():
        print(f"  WARNING: LibriSpeech path not found: {root}")
        return []

    samples = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        chapter_dir = trans_file.parent
        with open(trans_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                if len(parts) != 2:
                    continue
                utt_id, text = parts
                audio_path = chapter_dir / f"{utt_id}.flac"
                if not audio_path.exists():
                    continue
                text = text.strip().capitalize()
                text = text[0] + text[1:].lower() if len(text) > 1 else text
                samples.append({
                    "audio": str(audio_path),
                    "sentence": text,
                    "source": "librispeech",
                })
    print(f"  LibriSpeech samples loaded: {len(samples)}")
    return samples


def build_hf_dataset(train_samples, test_samples, output_dir):
    """Build HuggingFace DatasetDict."""
    from datasets import Audio, Dataset, DatasetDict

    def make_dataset(samples):
        return Dataset.from_dict({
            "audio": [s["audio"] for s in samples],
            "sentence": [s["sentence"] for s in samples],
            "source": [s["source"] for s in samples],
        }).cast_column("audio", Audio(sampling_rate=16000))

    train_ds = make_dataset(train_samples)
    test_ds = make_dataset(test_samples)

    ds = DatasetDict({"train": train_ds, "test": test_ds})

    hf_dir = Path(output_dir) / "hf"
    hf_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(hf_dir))

    print(f"  HF dataset saved to {hf_dir}")
    print(f"    Train: {len(ds['train'])} samples")
    print(f"    Test:  {len(ds['test'])} samples")
    return ds


def build_jsonl_dataset(train_samples, test_samples, output_dir, text_prefix):
    """Build Qwen3-ASR JSONL format."""
    jsonl_dir = Path(output_dir) / "jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)

    for split_name, samples in [("train", train_samples), ("eval", test_samples)]:
        path = jsonl_dir / f"{split_name}.jsonl"
        with open(path, "w") as f:
            for s in samples:
                entry = {
                    "audio": str(Path(s["audio"]).resolve()),
                    "text": f"{text_prefix}{s['sentence']}",
                }
                f.write(json.dumps(entry) + "\n")
        print(f"  JSONL {split_name}: {path} ({len(samples)} samples)")


def main():
    parser = argparse.ArgumentParser(description="Build training dataset")
    add_config_arg(parser)
    parser.add_argument("--format", choices=["hf", "jsonl", "both"], default="both",
                        help="Output format: 'hf' (HuggingFace), 'jsonl' (Qwen3), or 'both'")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    ds_cfg = cfg.dataset

    labels_path = Path(cfg.paths.manifests_dir) / "labels.csv"
    output_dir = cfg.paths.dataset_dir

    print("=" * 60)
    print("Build training dataset")
    print("=" * 60)
    print()

    # Load dispatch words from config path
    if hasattr(cfg, 'normalization') and hasattr(cfg.normalization, 'dispatch_words_path'):
        set_dispatch_words_path(cfg.normalization.dispatch_words_path)

    # Step 1: Load and normalize labels
    print("Step 1: Loading and normalizing labels...")
    p25_rows = load_labels(labels_path, ds_cfg.corrections_path)

    # Convert to dataset format
    p25_samples = []
    skipped = 0
    for r in p25_rows:
        text = r["scribe_text"].strip()
        if not text:
            skipped += 1
            continue
        audio_path = r.get("audio_processed_path", "")
        if not audio_path or not Path(audio_path).exists():
            skipped += 1
            continue
        p25_samples.append({
            "audio": audio_path,
            "sentence": text,
            "source": "p25",
        })
    print(f"  P25 samples: {len(p25_samples)} (skipped {skipped})")

    # Step 2: LibriSpeech
    print("\nStep 2: Loading LibriSpeech...")
    libri_samples = load_librispeech(ds_cfg.librispeech_path)

    target_libri = int(len(p25_samples) * ds_cfg.librispeech_ratio / (1 - ds_cfg.librispeech_ratio))
    target_libri = min(target_libri, len(libri_samples))
    print(f"  Target LibriSpeech: {target_libri} "
          f"({target_libri}/{len(p25_samples) + target_libri} = "
          f"{target_libri / max(len(p25_samples) + target_libri, 1) * 100:.1f}%)")

    random.seed(ds_cfg.seed)
    random.shuffle(libri_samples)
    libri_subset = libri_samples[:target_libri]

    # Step 3: Split and build
    print(f"\nStep 3: Building dataset (format={args.format})...")

    # Exclude gold eval samples if configured
    gold_ids = set()
    if hasattr(ds_cfg, 'gold_eval_path') and ds_cfg.gold_eval_path:
        gold_path = Path(ds_cfg.gold_eval_path)
        if gold_path.exists():
            with open(gold_path) as f:
                for r in csv.DictReader(f):
                    gold_ids.add(r.get("sample_id", ""))
            print(f"  Excluding {len(gold_ids)} gold eval samples from training")
            p25_samples = [s for s in p25_samples
                           if Path(s["audio"]).stem not in gold_ids]

    all_samples = p25_samples + libri_subset
    random.shuffle(all_samples)
    print(f"  Combined dataset: {len(all_samples)} samples")

    # Stratified split by source
    test_ratio = ds_cfg.test_ratio
    p25_all = [s for s in all_samples if s["source"] == "p25"]
    libri_all = [s for s in all_samples if s["source"] == "librispeech"]

    random.shuffle(p25_all)
    random.shuffle(libri_all)

    p25_test_n = int(len(p25_all) * test_ratio)
    libri_test_n = int(len(libri_all) * test_ratio)

    p25_test = p25_all[:p25_test_n]
    p25_train = p25_all[p25_test_n:]
    libri_test = libri_all[:libri_test_n]
    libri_train = libri_all[libri_test_n:]

    train_samples = p25_train + libri_train
    test_samples = p25_test + libri_test

    random.shuffle(train_samples)
    random.shuffle(test_samples)

    print(f"  Train: {len(train_samples)} (P25: {len(p25_train)}, LibriSpeech: {len(libri_train)})")
    print(f"  Test:  {len(test_samples)} (P25: {len(p25_test)}, LibriSpeech: {len(libri_test)})")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if args.format in ("hf", "both"):
        print("\nBuilding HuggingFace dataset...")
        build_hf_dataset(train_samples, test_samples, output_dir)

    if args.format in ("jsonl", "both"):
        print("\nBuilding Qwen3 JSONL dataset...")
        text_prefix = ds_cfg.qwen3_text_prefix
        build_jsonl_dataset(train_samples, test_samples, output_dir, text_prefix)

    # Sanity check
    print(f"\nSanity check -- first 3 train samples:")
    for s in train_samples[:3]:
        src = s["source"]
        text = s["sentence"][:80]
        print(f"  [{src}] {text}")

    print(f"\nDataset built at: {output_dir}")


if __name__ == "__main__":
    main()
