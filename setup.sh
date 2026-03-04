#!/bin/bash
# Setup script for P25 ASR training pipeline.
# Creates Python venv, installs deps, and verifies system tools.
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"

echo "=========================================="
echo "P25 ASR Training Pipeline Setup"
echo "=========================================="
echo ""

# Check system dependencies
echo "Checking system dependencies..."
for cmd in python3 sox ffmpeg; do
    if ! command -v $cmd &>/dev/null; then
        echo "  MISSING: $cmd"
        echo ""
        echo "Install with:"
        echo "  sudo apt install sox ffmpeg python3-venv  # Debian/Ubuntu"
        echo "  brew install sox ffmpeg                    # macOS"
        exit 1
    else
        echo "  OK: $cmd ($(command -v $cmd))"
    fi
done
echo ""

# Create venv
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating Python virtual environment at ${VENV_DIR}..."
    python3 -m venv "$VENV_DIR"
else
    echo "Venv already exists at ${VENV_DIR}"
fi

# Activate and install
echo "Installing Python dependencies..."
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip -q
pip install -r "${SCRIPT_DIR}/requirements.txt" -q

echo ""
echo "Verifying installation..."
python3 -c "
import yaml, datasets, transformers, peft, evaluate, soundfile
print(f'  PyYAML:       {yaml.__version__}')
print(f'  datasets:     {datasets.__version__}')
print(f'  transformers: {transformers.__version__}')
print(f'  peft:         {peft.__version__}')
print(f'  soundfile:    {soundfile.__version__}')
"

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Activate the venv with:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
echo "Set your ElevenLabs API key:"
echo "  export ELEVENLABS_API_KEY='sk_...'"
echo ""
echo "Then run the pipeline:"
echo "  python 01_catalog.py --source filesystem --config config.yaml"
echo "  python 02_select.py --config config.yaml"
echo "  python 03_preprocess.py --config config.yaml"
echo "  python 04_label.py --config config.yaml"
echo "  python 05_build_dataset.py --format both --config config.yaml"
echo "  python 06_train.py --architecture qwen3-asr --config config.yaml"
echo "  python 07_evaluate.py --config config.yaml"
