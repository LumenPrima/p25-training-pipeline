"""ElevenLabs Scribe v2 client for pseudo-labeling."""

import json
import threading
from pathlib import Path

from elevenlabs import ElevenLabs


_local = threading.local()


def _get_client(api_key):
    """Thread-local ElevenLabs client."""
    if not hasattr(_local, "client") or _local._api_key != api_key:
        _local.client = ElevenLabs(api_key=api_key)
        _local._api_key = api_key
    return _local.client


def result_to_dict(result):
    """Convert Scribe SDK result object to a JSON-serializable dict."""
    d = {
        "language_code": getattr(result, "language_code", None),
        "language_probability": getattr(result, "language_probability", None),
        "text": getattr(result, "text", None),
    }
    if hasattr(result, "words") and result.words:
        d["words"] = []
        for w in result.words:
            wd = {
                "text": w.text,
                "start": getattr(w, "start", None),
                "end": getattr(w, "end", None),
                "type": getattr(w, "type", None),
                "speaker_id": getattr(w, "speaker_id", None),
                "logprob": getattr(w, "logprob", None),
            }
            d["words"].append(wd)
    if hasattr(result, "transcription_id"):
        d["transcription_id"] = result.transcription_id
    return d


def transcribe_file(audio_path, api_key, model_id="scribe_v2", language_code="eng"):
    """Transcribe a single file with Scribe v2.

    Returns (result_dict, text, word_count, mean_logprob, min_logprob, error).
    """
    client = _get_client(api_key)
    try:
        with open(audio_path, "rb") as f:
            result = client.speech_to_text.convert(
                file=f,
                model_id=model_id,
                language_code=language_code,
                tag_audio_events=False,
                timestamps_granularity="word",
            )
        rd = result_to_dict(result)
        text = result.text.strip() if result.text else ""

        mean_logprob = 0.0
        min_logprob = 0.0
        if hasattr(result, "words") and result.words:
            word_count = len([w for w in result.words if w.type == "word"])
            logprobs = [w.logprob for w in result.words
                        if hasattr(w, "logprob") and w.logprob is not None and w.type == "word"]
            if logprobs:
                mean_logprob = round(sum(logprobs) / len(logprobs), 4)
                min_logprob = round(min(logprobs), 4)
        else:
            word_count = len(text.split()) if text else 0

        return rd, text, word_count, mean_logprob, min_logprob, None
    except Exception as e:
        return None, "", 0, 0.0, 0.0, str(e)


def quality_check(text, word_count, duration, min_words=3, max_wps=8, min_ascii=0.9):
    """Return a quality flag: 'ok', 'empty', 'too_short', 'hallucination', 'non_ascii'."""
    if not text:
        return "empty"
    if word_count < min_words:
        return "too_short"
    if duration > 0 and word_count > duration * max_wps:
        return "hallucination"
    if sum(c.isascii() for c in text) / max(len(text), 1) < min_ascii:
        return "non_ascii"
    return "ok"


def save_sidecar(result_dict, audio_path):
    """Save full Scribe response as sidecar JSON next to audio file."""
    if result_dict:
        sidecar_path = Path(audio_path).with_suffix(".scribe.json")
        with open(sidecar_path, "w") as f:
            json.dump(result_dict, f)
