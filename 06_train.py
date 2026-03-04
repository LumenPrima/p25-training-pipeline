#!/usr/bin/env python3
"""Launch training for Qwen3-ASR SFT or Whisper LoRA.

Two architectures:
  --architecture whisper-lora  Load HF dataset, apply LoRA, run Seq2SeqTrainer
  --architecture qwen3-asr     Invoke Qwen3 SFT script (local or --remote via SSH)

Input:  dataset/ (HF or JSONL)
Output: Model checkpoints in output/
"""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

from config import add_config_arg, load_config, resolve_config_path


def train_whisper_lora(cfg):
    """Whisper LoRA fine-tuning with Seq2SeqTrainer."""
    import evaluate
    import numpy as np
    import soundfile as sf
    import torch
    from datasets import Dataset as HFDataset, concatenate_datasets, load_from_disk
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    tcfg = cfg.training.whisper_lora
    dataset_path = str(Path(cfg.paths.dataset_dir) / "hf")
    output_dir = str(Path(cfg.paths.output_dir) / "whisper-lora")

    num_gpus = torch.cuda.device_count()
    effective_batch = tcfg.per_device_batch * tcfg.gradient_accumulation * max(num_gpus, 1)

    print("=" * 60)
    print("Whisper LoRA fine-tuning")
    print(f"  Base model: {tcfg.base_model}")
    print(f"  LoRA: r={tcfg.lora_r}, alpha={tcfg.lora_alpha}")
    print(f"  LR: {tcfg.learning_rate}, Epochs: {tcfg.epochs}")
    print(f"  GPUs: {num_gpus}")
    print(f"  Batch: {tcfg.per_device_batch} x {tcfg.gradient_accumulation} x {max(num_gpus,1)} GPU = {effective_batch} effective")
    print("=" * 60)
    print()

    # Load model + processor
    print("Loading model and processor...")
    processor = WhisperProcessor.from_pretrained(tcfg.base_model)
    model = WhisperForConditionalGeneration.from_pretrained(
        tcfg.base_model,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"

    # Apply LoRA
    print("Applying LoRA adapter...")
    lora_config = LoraConfig(
        r=tcfg.lora_r,
        lora_alpha=tcfg.lora_alpha,
        target_modules=tcfg.target_modules,
        lora_dropout=tcfg.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    print("\nLoading dataset...")
    dataset = load_from_disk(dataset_path)
    print(f"  Train: {len(dataset['train'])}")
    print(f"  Test:  {len(dataset['test'])}")

    # Build LibriSpeech path index
    libri_root = Path(cfg.dataset.librispeech_path)
    _libri_index = {}
    if libri_root.exists():
        print("Building LibriSpeech path index...")
        for flac in libri_root.rglob("*.flac"):
            _libri_index[flac.name] = str(flac)
        print(f"  Indexed {len(_libri_index)} LibriSpeech files")

    proc_dir = Path(cfg.paths.audio_processed_dir)

    def resolve_audio_path(basename, source):
        if source == "p25":
            p = proc_dir / basename
            if p.exists():
                return str(p)
            return basename
        else:
            return _libri_index.get(basename, basename)

    def extract_audio_paths(ds):
        sources = ds["source"]
        basenames = [ds._data.column('audio')[i].as_py()['path'] for i in range(len(ds))]
        return [resolve_audio_path(b, s) for b, s in zip(basenames, sources)]

    print("Extracting audio paths...")
    train_paths = extract_audio_paths(dataset["train"])
    test_paths = extract_audio_paths(dataset["test"])

    dataset["train"] = dataset["train"].add_column("audio_path", train_paths)
    dataset["test"] = dataset["test"].add_column("audio_path", test_paths)

    # Preprocessing
    def prepare_example(example):
        audio_array, sr = sf.read(example["audio_path"], dtype='float32')
        if sr != 16000:
            import librosa
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
        input_features = processor.feature_extractor(
            audio_array, sampling_rate=16000
        ).input_features[0]
        labels = processor.tokenizer(example["sentence"]).input_ids
        return {"input_features": input_features, "labels": labels}

    def preprocess_split(ds, split_name, chunk_size=1000):
        paths = ds["audio_path"]
        sentences = ds["sentence"]
        n = len(ds)
        chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            feats = []
            labs = []
            for i in range(start, end):
                row = prepare_example({"audio_path": paths[i], "sentence": sentences[i]})
                feats.append(row["input_features"])
                labs.append(row["labels"])
            chunks.append(HFDataset.from_dict({"input_features": feats, "labels": labs}))
            print(f"  [{split_name}] {end}/{n}", flush=True)
        return concatenate_datasets(chunks)

    print("\nPreprocessing train set...")
    train_processed = preprocess_split(dataset["train"], "train")
    print("Preprocessing test set...")
    test_processed = preprocess_split(dataset["test"], "test")

    # Data collator
    @dataclass
    class SpeechCollator:
        processor: Any

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
            input_features = [{"input_features": f["input_features"]} for f in features]
            label_features = [{"input_ids": f["labels"]} for f in features]

            batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100
            )

            if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]

            batch["labels"] = labels
            return batch

    # Metrics
    wer_metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # Training
    print("\nConfiguring trainer...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=tcfg.per_device_batch,
        per_device_eval_batch_size=tcfg.per_device_batch,
        gradient_accumulation_steps=tcfg.gradient_accumulation,
        learning_rate=tcfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=tcfg.warmup_ratio,
        weight_decay=tcfg.weight_decay,
        num_train_epochs=tcfg.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        fp16=tcfg.fp16,
        predict_with_generate=True,
        generation_max_length=tcfg.generation_max_length,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        gradient_checkpointing=tcfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=tcfg.dataloader_num_workers,
        report_to=["tensorboard"],
        save_total_limit=tcfg.save_total_limit,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_processed,
        eval_dataset=test_processed,
        data_collator=SpeechCollator(processor=processor),
        compute_metrics=compute_metrics,
        processing_class=processor.tokenizer,
    )

    steps_per_epoch = len(train_processed) // (tcfg.per_device_batch * tcfg.gradient_accumulation * max(num_gpus, 1))
    print(f"\nStarting training...")
    print(f"  Steps/epoch: ~{steps_per_epoch}")
    print(f"  Total steps: ~{steps_per_epoch * tcfg.epochs}")
    print()

    trainer.train()

    # Save
    final_dir = f"{output_dir}/final"
    print(f"\nSaving final model to {final_dir}...")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)

    print("\nTraining complete!")
    print(f"  Model saved to: {final_dir}")


def train_qwen3(cfg, remote=False):
    """Qwen3-ASR SFT training (local or remote)."""
    tcfg = cfg.training.qwen3
    jsonl_dir = Path(cfg.paths.dataset_dir) / "jsonl"
    train_jsonl = jsonl_dir / "train.jsonl"
    eval_jsonl = jsonl_dir / "eval.jsonl"
    output_dir = str(Path(cfg.paths.output_dir) / f"qwen3-asr-p25")

    if not train_jsonl.exists():
        print(f"ERROR: Training data not found at {train_jsonl}", file=sys.stderr)
        print("Run 05_build_dataset.py --format jsonl first.", file=sys.stderr)
        sys.exit(1)

    if remote:
        rcfg = tcfg.remote
        ssh_host = rcfg.ssh_host
        ssh_user = rcfg.ssh_user
        remote_dir = rcfg.remote_dir

        print("=" * 60)
        print(f"Qwen3-ASR SFT on {ssh_host} (remote)")
        print("=" * 60)

        # Create remote dirs
        print("Setting up remote directories...")
        subprocess.run(
            ["ssh", f"{ssh_user}@{ssh_host}",
             f"mkdir -p {remote_dir}/training_data/audio"],
            check=True, timeout=30,
        )

        # Rewrite JSONL with remote paths
        print("Rewriting audio paths for remote...")
        proc_dir = str(Path(cfg.paths.audio_processed_dir).resolve())
        for split, local_path in [("train", train_jsonl), ("eval", eval_jsonl)]:
            remote_jsonl = jsonl_dir / f"{split}_remote.jsonl"
            with open(local_path) as fi, open(remote_jsonl, "w") as fo:
                for line in fi:
                    d = json.loads(line)
                    d["audio"] = d["audio"].replace(proc_dir, f"{remote_dir}/training_data/audio")
                    fo.write(json.dumps(d) + "\n")

        # Sync audio
        print("Syncing audio to remote (rsync)...")
        subprocess.run(
            ["rsync", "-av", "--progress", "--ignore-existing",
             f"{proc_dir}/", f"{ssh_user}@{ssh_host}:{remote_dir}/training_data/audio/"],
            timeout=3600,
        )

        # Copy JSONL
        print("Copying training files...")
        subprocess.run(
            ["scp",
             str(jsonl_dir / "train_remote.jsonl"),
             f"{ssh_user}@{ssh_host}:{remote_dir}/train.jsonl"],
            check=True, timeout=60,
        )
        subprocess.run(
            ["scp",
             str(jsonl_dir / "eval_remote.jsonl"),
             f"{ssh_user}@{ssh_host}:{remote_dir}/eval.jsonl"],
            check=True, timeout=60,
        )

        # Launch training
        sft_script = tcfg.sft_script
        model_size = tcfg.base_model.split("-")[-1]  # e.g., "0.6B"
        remote_output = f"{remote_dir}/qwen3-asr-p25-{model_size}"

        cmd = (
            f"cd {remote_dir} && nohup .venv/bin/python3 {sft_script} "
            f"--model_path {tcfg.base_model} "
            f"--train_file {remote_dir}/train.jsonl "
            f"--eval_file {remote_dir}/eval.jsonl "
            f"--output_dir {remote_output} "
            f"--batch_size {tcfg.batch_size} "
            f"--grad_acc {tcfg.gradient_accumulation} "
            f"--lr {tcfg.learning_rate} "
            f"--epochs {tcfg.epochs} "
            f"--log_steps {tcfg.log_steps} "
            f"--save_steps {tcfg.save_steps} "
            f"--save_total_limit {tcfg.save_total_limit} "
            f"--warmup_ratio {tcfg.warmup_ratio} "
            f"--num_workers {tcfg.num_workers} "
            f"> {remote_dir}/train.log 2>&1 &"
        )

        print(f"\nLaunching training on {ssh_host}...")
        subprocess.run(["ssh", f"{ssh_user}@{ssh_host}", cmd], timeout=30)

        print(f"\nTraining launched in background on {ssh_host}.")
        print(f"Monitor: ssh {ssh_host} 'tail -f {remote_dir}/train.log'")
        print(f"Check GPU: ssh {ssh_host} 'nvidia-smi'")

    else:
        print("=" * 60)
        print("Qwen3-ASR SFT (local)")
        print("=" * 60)

        sft_script = tcfg.sft_script
        if not Path(sft_script).exists():
            print(f"ERROR: SFT script not found at {sft_script}", file=sys.stderr)
            sys.exit(1)

        cmd = [
            sys.executable, sft_script,
            "--model_path", tcfg.base_model,
            "--train_file", str(train_jsonl),
            "--eval_file", str(eval_jsonl),
            "--output_dir", output_dir,
            "--batch_size", str(tcfg.batch_size),
            "--grad_acc", str(tcfg.gradient_accumulation),
            "--lr", str(tcfg.learning_rate),
            "--epochs", str(tcfg.epochs),
            "--log_steps", str(tcfg.log_steps),
            "--save_steps", str(tcfg.save_steps),
            "--save_total_limit", str(tcfg.save_total_limit),
            "--warmup_ratio", str(tcfg.warmup_ratio),
            "--num_workers", str(tcfg.num_workers),
        ]

        print(f"Launching: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

        print(f"\nTraining complete! Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Launch model training")
    add_config_arg(parser)
    parser.add_argument("--architecture", choices=["whisper-lora", "qwen3-asr"], required=True,
                        help="Training architecture")
    parser.add_argument("--remote", action="store_true",
                        help="Run Qwen3 training on remote host (via SSH)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))

    if args.architecture == "whisper-lora":
        train_whisper_lora(cfg)
    else:
        train_qwen3(cfg, remote=args.remote)


if __name__ == "__main__":
    main()
