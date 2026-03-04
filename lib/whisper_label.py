"""Local Whisper teacher model for pseudo-labeling."""

import json
from pathlib import Path

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

_model = None
_processor = None
_device = None


def load_whisper(model_id="openai/whisper-large-v3", device=None):
    """Load Whisper model and processor (cached after first call)."""
    global _model, _processor, _device
    if _model is not None:
        return

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    _device = device

    print(f"Loading Whisper teacher: {model_id} on {device}...")
    _processor = WhisperProcessor.from_pretrained(model_id)
    _model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16 if "cuda" in device else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    _model.eval()


def transcribe_file(audio_path, model_id="openai/whisper-large-v3", device=None):
    """Transcribe a single file with local Whisper.

    Returns (result_dict, text, word_count, mean_logprob, min_logprob, error).
    Same signature as lib.scribe.transcribe_file for drop-in use.
    """
    try:
        load_whisper(model_id, device)

        audio, sr = sf.read(str(audio_path), dtype="float32")
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        inputs = _processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(_device, dtype=_model.dtype)

        with torch.no_grad():
            output = _model.generate(
                feats, language="en", task="transcribe",
                max_new_tokens=225, return_dict_in_generate=True,
                output_scores=True,
            )

        ids = output.sequences
        text = _processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        word_count = len(text.split()) if text else 0

        # Compute token-level log probabilities
        mean_logprob = 0.0
        min_logprob = 0.0
        if output.scores:
            import torch.nn.functional as F
            logprobs_list = []
            for step, score in enumerate(output.scores):
                log_probs = F.log_softmax(score, dim=-1)
                token_id = ids[0, step + 1]  # +1 because sequences includes the decoder start token
                token_logprob = log_probs[0, token_id].item()
                # Skip special tokens
                if token_id < _processor.tokenizer.vocab_size:
                    logprobs_list.append(token_logprob)
            if logprobs_list:
                mean_logprob = round(sum(logprobs_list) / len(logprobs_list), 4)
                min_logprob = round(min(logprobs_list), 4)

        result_dict = {
            "text": text,
            "model": model_id,
            "word_count": word_count,
            "mean_logprob": mean_logprob,
            "min_logprob": min_logprob,
        }

        return result_dict, text, word_count, mean_logprob, min_logprob, None
    except Exception as e:
        return None, "", 0, 0.0, 0.0, str(e)


def save_sidecar(result_dict, audio_path):
    """Save Whisper result as sidecar JSON next to audio file."""
    if result_dict:
        sidecar_path = Path(audio_path).with_suffix(".whisper.json")
        with open(sidecar_path, "w") as f:
            json.dump(result_dict, f)
