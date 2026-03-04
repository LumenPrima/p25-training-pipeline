"""Sox audio preprocessing helper."""

import os
import subprocess
import tempfile
from pathlib import Path


# Default sox effects chain for P25 dispatch audio
DEFAULT_SOX_EFFECTS = [
    "rate", "16000",
    "channels", "1",
    "sinc", "300-3400",
    "bandreject", "1200", "5q",
    "bandreject", "1800", "5q",
    "bandreject", "1000", "8q",
    "norm", "-3",
]


def process_one(sample_id, raw_path, output_dir, sox_effects=None):
    """Process a single audio file through sox.

    For M4A/MP4/MP3/OGG: ffmpeg -> temp WAV -> sox.
    For WAV: sox directly.
    Idempotent: skips if output exists and is non-empty.

    Returns (sample_id, output_path, error).
    """
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    out_path = output_dir / f"{sample_id}.wav"
    effects = sox_effects or DEFAULT_SOX_EFFECTS

    if out_path.exists() and out_path.stat().st_size > 0:
        return sample_id, str(out_path), None

    try:
        if raw_path.suffix.lower() in (".m4a", ".mp4", ".mp3", ".ogg"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_path), "-ar", "16000",
                     "-ac", "1", "-f", "wav", tmp_path],
                    capture_output=True, timeout=30, check=True,
                )
                subprocess.run(
                    ["sox", tmp_path, str(out_path)] + effects,
                    capture_output=True, timeout=30, check=True,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        else:
            subprocess.run(
                ["sox", str(raw_path), str(out_path)] + effects,
                capture_output=True, timeout=30, check=True,
            )

        if out_path.exists() and out_path.stat().st_size > 0:
            return sample_id, str(out_path), None
        else:
            return sample_id, None, "output file empty or missing"

    except subprocess.CalledProcessError as e:
        err = e.stderr.decode()[:200] if e.stderr else str(e)
        return sample_id, None, err
    except Exception as e:
        return sample_id, None, str(e)[:200]
