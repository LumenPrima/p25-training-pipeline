# P25 ASR Training Pipeline

Fine-tune ASR models (Whisper, Qwen3-ASR) on P25 trunked radio dispatch audio using ElevenLabs Scribe v2 pseudo-labels.

## Prerequisites

**Hardware:**
- NVIDIA GPU with 16+ GB VRAM (24 GB recommended for Whisper large-v3 LoRA)
- 50+ GB disk space (audio files + model checkpoints)

**Software:**
- Python 3.10+
- sox (audio preprocessing)
- ffmpeg (audio format conversion)
- CUDA toolkit matching your PyTorch version

```bash
# Debian/Ubuntu
sudo apt install sox ffmpeg python3-venv

# macOS
brew install sox ffmpeg
```

**Accounts:**
- [ElevenLabs](https://elevenlabs.io) API key (for Scribe v2 pseudo-labeling, ~$0.28/hour of audio)

## Setup

```bash
# 1. Install dependencies
bash setup.sh
source .venv/bin/activate

# 2. Set API keys
export ELEVENLABS_API_KEY='sk_...'

# 3. If using API audio source with authentication:
export TR_ENGINE_TOKEN='your-read-token-here'
```

## Configuration

Copy `config.yaml` and edit it for your setup. The key sections you need to customize:

### Audio Source

Pick one of two modes:

**API mode** — pulls call metadata + audio from a [tr-engine](https://github.com/LumenPrima/tr-engine) REST API:
```yaml
sources:
  api:
    base_url: "https://your-tr-engine-host/api/v1"
    systems: ["site1", "site2"]          # site short names to include
    tag_targets:                          # talkgroup tags to sample from
      - "Law Dispatch"
      - "Fire Dispatch"
```

**Filesystem mode** — scans a remote directory tree via SSH for audio files + JSON sidecar metadata (trunk-recorder output format):
```yaml
sources:
  filesystem:
    ssh_host: "your-server"
    ssh_user: "your-user"
    audio_root: "/path/to/tr_audio"      # directory containing county subdirs
    counties: ["county1", "county2"]
```

### Selection Targets

```yaml
selection:
  target_hours: 20.0     # for API mode: target total audio duration
  target_count: 20000    # for filesystem mode: target sample count
  duration_min: 2        # minimum call duration (seconds)
  duration_max: 60       # maximum call duration (seconds)
```

### Training

```yaml
training:
  whisper_lora:
    base_model: "openai/whisper-large-v3"   # or whisper-small, whisper-tiny
    epochs: 5
    learning_rate: 1.0e-3
    lora_r: 32
    lora_alpha: 64

  qwen3:
    base_model: "Qwen/Qwen3-ASR-0.6B"      # or Qwen3-ASR-1.7B
    epochs: 3
    learning_rate: 2.0e-5
    batch_size: 8
```

### Paths

All output directories — change these to wherever you want pipeline outputs:
```yaml
paths:
  manifests_dir: "manifests"
  audio_raw_dir: "audio/raw"
  audio_processed_dir: "audio/processed"
  dataset_dir: "dataset"
  output_dir: "output"
```

### LibriSpeech (optional but recommended)

To prevent catastrophic forgetting on general English, the pipeline mixes in LibriSpeech data during dataset building. Download train-clean-100 and point the config at it:

```bash
# Download (~6 GB)
wget https://www.openslr.org/resources/12/train-clean-100.tar.gz
tar xzf train-clean-100.tar.gz
```

```yaml
dataset:
  librispeech_path: "/path/to/LibriSpeech/train-clean-100"
  librispeech_ratio: 0.25    # 25% of training data will be LibriSpeech
```

Set `librispeech_ratio: 0` to skip LibriSpeech entirely.

## Running the Pipeline

Each script is numbered and feeds into the next. All accept `--config path/to/config.yaml`.

### Step 1: Build Catalog

Discover available audio and build a catalog of candidates.

```bash
# From tr-engine API
python 01_catalog.py --source api --config config.yaml

# Or from filesystem via SSH
python 01_catalog.py --source filesystem --config config.yaml
```

**Output:** `manifests/catalog.csv` — one row per candidate with metadata (talkgroup, duration, emergency flag, etc.)

### Step 2: Select Samples

Stratified sampling to build a balanced training set across talkgroup tags, duration buckets, sites, and emergency calls.

```bash
python 02_select.py --config config.yaml

# For a second round that avoids re-selecting previous samples:
python 02_select.py --exclude manifests/previous_selected.csv --config config.yaml
```

**Output:** `manifests/selected.csv` with cost estimate for Scribe labeling

### Step 3: Download + Preprocess

Downloads audio (via HTTP from API, or SCP from filesystem) and runs sox preprocessing: resample to 16kHz mono, bandpass filter (300-3400 Hz), notch filters for dispatch tones, normalize to -3 dB.

```bash
python 03_preprocess.py --config config.yaml

# Or run phases separately:
python 03_preprocess.py --download-only --config config.yaml
python 03_preprocess.py --process-only --config config.yaml
```

**Output:** `audio/raw/` (original files), `audio/processed/` (16kHz mono WAV), `manifests/processed.csv`

### Step 4: Pseudo-Label with Teacher Model

Transcribes each processed audio file using a teacher model, then applies quality filtering (minimum word count, words-per-second hallucination check, ASCII ratio).

Two teacher models are supported:

```bash
# ElevenLabs Scribe v2 (requires ELEVENLABS_API_KEY, ~$0.28/hr of audio)
python 04_label.py --teacher scribe --config config.yaml

# Local Whisper (free, runs on GPU, no API key needed)
python 04_label.py --teacher whisper --config config.yaml

# Dry run to check file counts without labeling:
python 04_label.py --teacher whisper --dry-run --config config.yaml
```

**Scribe v2** is the higher-quality teacher (better on domain vocabulary) but costs ~$0.28/hour. **Whisper** is free and runs locally on GPU but may produce lower-quality labels for domain-specific terms. Both produce the same output format.

Configure which Whisper model to use for local labeling in config.yaml:
```yaml
labeling:
  whisper_model: "openai/whisper-large-v3"   # or whisper-medium, whisper-small
```

**Output:** `manifests/labels.csv` with transcriptions and quality flags. Sidecar JSON files alongside each processed WAV.

### Step 5: Build Dataset

Normalizes transcription text (dispatch word corrections, number formatting), optionally mixes in LibriSpeech, and builds training/test splits.

```bash
# Build both HuggingFace and Qwen3 JSONL formats
python 05_build_dataset.py --format both --config config.yaml

# Or just one:
python 05_build_dataset.py --format hf --config config.yaml
python 05_build_dataset.py --format jsonl --config config.yaml
```

**Output:** `dataset/hf/` (HuggingFace DatasetDict for Whisper LoRA) and/or `dataset/jsonl/` (train.jsonl + eval.jsonl for Qwen3-ASR SFT)

### Step 6: Train

```bash
# Whisper LoRA (runs locally on GPU)
python 06_train.py --architecture whisper-lora --config config.yaml

# Qwen3-ASR SFT (locally)
python 06_train.py --architecture qwen3-asr --config config.yaml

# Qwen3-ASR SFT (on remote GPU host via SSH)
python 06_train.py --architecture qwen3-asr --remote --config config.yaml
```

**Whisper LoRA** produces a LoRA adapter at `output/whisper-lora/final/` that can be loaded with PEFT for inference or merged into the base model.

**Qwen3-ASR** produces full model checkpoints at `output/qwen3-asr-p25/`.

### Step 7: Evaluate

Runs all configured models on a held-out evaluation set and outputs transcriptions side-by-side for WER comparison.

```bash
python 07_evaluate.py --config config.yaml

# Run specific models only:
python 07_evaluate.py --models whisper_stock whisper_lora --config config.yaml
```

You need to prepare evaluation data first:
1. Select a small set of audio files (~10-20) that were NOT in training
2. Preprocess them with the same sox pipeline
3. Place them in the `eval_audio_dir` specified in config
4. Configure models in the `evaluation.models` section of config.yaml

**Output:** `output/eval_results.csv` — fill in the `human_transcript` column by listening to each file, then compute WER against each model's output.

### Browse + Correct Labels

After labeling (step 4), you can review and correct transcriptions in a web UI before building the dataset:

```bash
python browse_dataset.py --config config.yaml

# Or point at a specific labels file:
python browse_dataset.py --labels manifests/labels.csv --config config.yaml
```

Opens a browser UI at `http://localhost:8888` with:
- Filter by source type, talkgroup, duration, quality, emergency
- Sort by confidence (lowest first to find errors), duration, text
- Inline editing — click any transcription to correct it (Ctrl+Enter to save)
- Mark transcriptions as verified (checkmark button)
- Audio playback for each sample

Corrections are saved to `manifests/corrections.json` and automatically applied during dataset building (step 5).

## Pipeline Steps (Summary)

| Step | Script | Input | Output |
|------|--------|-------|--------|
| 1 | `01_catalog.py` | API or filesystem | `manifests/catalog.csv` |
| 2 | `02_select.py` | `catalog.csv` | `manifests/selected.csv` |
| 3 | `03_preprocess.py` | `selected.csv` | `audio/processed/`, `manifests/processed.csv` |
| 4 | `04_label.py` | `processed.csv` | `manifests/labels.csv` |
| 5 | `05_build_dataset.py` | `labels.csv` | `dataset/` (HF + JSONL) |
| 6 | `06_train.py` | `dataset/` | `output/` (model checkpoints) |
| 7 | `07_evaluate.py` | eval audio | `output/eval_results.csv` |

## Environment Variables

| Variable | Required | Used By | Description |
|----------|----------|---------|-------------|
| `ELEVENLABS_API_KEY` | If using `--teacher scribe` | `04_label.py`, `07_evaluate.py` | ElevenLabs API key for Scribe v2 |
| `TR_ENGINE_TOKEN` | If API requires auth | `01_catalog.py`, `03_preprocess.py` | Bearer token for tr-engine API |

## Resume Safety

Every script checks for existing outputs and skips completed work. If a script is interrupted, re-run it to resume from where it left off. No data is lost or duplicated.

## File Structure

```
training/
  config.yaml              # All parameters (no secrets)
  config.py                # Config loader + path resolver
  01_catalog.py            # Build catalog
  02_select.py             # Stratified selection
  03_preprocess.py         # Download + sox
  04_label.py              # Pseudo-labeling (Scribe v2 or local Whisper)
  05_build_dataset.py      # Normalize + build dataset
  06_train.py              # Training launcher
  07_evaluate.py           # Multi-model evaluation
  browse_dataset.py        # Web UI for reviewing/correcting labels
  lib/
    normalize_text.py      # Dispatch word + number normalization
    audio.py               # Sox preprocessing helper
    scribe.py              # Scribe v2 client + quality filter
  data/
    dispatch_words.json    # Domain-specific word corrections
  requirements.txt
  setup.sh
```

## Customization

**Domain vocabulary corrections** — edit `data/dispatch_words.json` to add word substitutions specific to your radio system. These fix common Scribe misrecognitions (e.g., "Medicaid" → "Medic 8").

**Sox effects chain** — the `preprocessing.sox_effects` array in config.yaml is passed directly to sox. Adjust bandpass frequencies and notch filters for your radio system's tone plan.

**Selection strategy** — adjust `selection.tag_proportions` to weight certain talkgroup categories more heavily. Set `selection.emergency_min` to ensure a minimum number of emergency calls in the training set.
