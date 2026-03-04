#!/usr/bin/env python3
"""Multi-model WER evaluation on fresh audio.

Runs all configured models on eval audio files and outputs a CSV
with transcriptions side-by-side for human review.

Models are configured in config.yaml evaluation.models section.

Input:  eval audio dir + optional selection JSON
Output: eval_results.csv + formatted report
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from config import add_config_arg, load_config, require_api_key, resolve_config_path

sys.stdout.reconfigure(line_buffering=True)


def run_whisper(audio_files, model_id, device, lora_path=None, label=""):
    """Run Whisper model on audio files."""
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True
    ).to(device)

    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path).to(device)
        print(f"  LoRA loaded from {lora_path}")

    model.eval()
    results = {}
    start = time.time()

    for af in audio_files:
        audio, sr = sf.read(str(af), dtype="float32")
        inputs = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device, dtype=torch.float16)

        with torch.no_grad():
            ids = model.generate(feats, language="en", task="transcribe", max_new_tokens=225)
        text = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        results[af.stem] = text
        print(f"  [{af.stem}] {text[:80]}")

    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s")

    del model
    import torch
    torch.cuda.empty_cache()

    return results


def run_qwen3(audio_files, model_path, device, label=""):
    """Run Qwen3-ASR model on audio files."""
    import torch

    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")

    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=device, max_new_tokens=256,
    )
    results = {}
    start = time.time()

    for af in audio_files:
        out = model.transcribe(audio=str(af), language="English")
        text = out[0].text.strip() if out else ""
        results[af.stem] = text
        print(f"  [{af.stem}] {text[:80]}")

    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s")

    del model
    import torch
    torch.cuda.empty_cache()

    return results


def run_scribe(audio_files, api_key, label="scribe_v2"):
    """Run ElevenLabs Scribe v2 on audio files."""
    from elevenlabs import ElevenLabs

    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")

    client = ElevenLabs(api_key=api_key)
    results = {}
    start = time.time()

    for af in audio_files:
        try:
            with open(af, "rb") as f:
                result = client.speech_to_text.convert(
                    file=f,
                    model_id="scribe_v2",
                    language_code="eng",
                    tag_audio_events=False,
                )
            text = result.text.strip() if result.text else ""
        except Exception as e:
            text = f"[ERROR: {e}]"
        results[af.stem] = text
        print(f"  [{af.stem}] {text[:80]}")

    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s")

    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-model evaluation")
    add_config_arg(parser)
    parser.add_argument("--models", nargs="*", default=None,
                        help="Run only these model labels (default: all)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    eval_cfg = cfg.evaluation

    eval_dir = Path(eval_cfg.eval_audio_dir)
    device = eval_cfg.device
    output_csv = Path(cfg.paths.output_dir) / "eval_results.csv"

    print("=" * 60)
    print("Multi-model evaluation")
    print("=" * 60)

    # Load audio files
    audio_files = sorted(eval_dir.glob("*.wav"))
    if not audio_files:
        print(f"ERROR: No WAV files found in {eval_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Eval files: {len(audio_files)}")

    # Load metadata if available
    call_meta = {}
    sel_path = Path(eval_cfg.selection_json) if hasattr(eval_cfg, 'selection_json') else None
    if sel_path and sel_path.exists():
        with open(sel_path) as f:
            calls = json.load(f)
        call_meta = {str(c.get("call_id", "")): c for c in calls}

    # Build results rows
    rows = []
    for af in audio_files:
        meta = call_meta.get(af.stem, {})
        rows.append({
            "sample_id": af.stem,
            "tg_tag": meta.get("tg_tag", ""),
            "duration": meta.get("duration", 0),
            "audio_path": str(af),
        })

    # Run models
    model_labels = []
    for model_cfg in eval_cfg.models:
        label = model_cfg.label
        mtype = model_cfg.type

        if args.models and label not in args.models:
            continue

        model_labels.append(label)

        if mtype == "whisper":
            model_id = model_cfg.model_id
            lora_path = getattr(model_cfg, "lora_path", None)
            results = run_whisper(audio_files, model_id, device, lora_path, label)
        elif mtype == "qwen3":
            model_path = model_cfg.model_path
            results = run_qwen3(audio_files, model_path, device, label)
        elif mtype == "scribe":
            api_key = require_api_key(cfg)
            results = run_scribe(audio_files, api_key, label)
        else:
            print(f"  Unknown model type: {mtype}", file=sys.stderr)
            continue

        for r in rows:
            r[label] = results.get(r["sample_id"], "")

    # Write output
    Path(cfg.paths.output_dir).mkdir(parents=True, exist_ok=True)

    fieldnames = ["sample_id", "tg_tag", "duration"] + model_labels + ["human_transcript"]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            r["human_transcript"] = ""
            writer.writerow(r)

    print(f"\n{'='*60}")
    print(f"Output: {output_csv}")
    print(f"{'='*60}")
    print("Fill in 'human_transcript' column by listening to each audio file.")
    print("Then compute WER against each model's output.")


if __name__ == "__main__":
    main()
