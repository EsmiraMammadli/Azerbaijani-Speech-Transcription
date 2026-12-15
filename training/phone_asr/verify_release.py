"""Verify one private Whisper release and optionally transcribe a local test WAV.

Uses a read-only HF login or HF_TOKEN. Only hashes and aggregate status are
printed. The optional waveform and decoded text stay in the local process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from prepare_model import REVISIONS
from publish_release import ALLOW, METRIC_KEYS, REPOS, REQUIRED, TOP_KEYS


def check_files(names: set[str]) -> None:
    if not REQUIRED <= names <= ALLOW | {".gitattributes"}:
        raise ValueError("Unexpected files or missing release artifacts")
    if not names.intersection({"processor_config.json", "preprocessor_config.json"}):
        raise ValueError("Missing feature extractor")
    if "tokenizer.json" not in names and not {"vocab.json", "merges.txt"} <= names:
        raise ValueError("Missing tokenizer data")


def check_metrics(kind: str, data: dict) -> None:
    expected = {
        "base_revision": REVISIONS[kind], "seed": 42, "beams": 5,
        "train_clips": 392, "val_clips": 42, "test_clips": 46,
        "test_calls": 7, "reference_words": 1728,
    }
    if set(data) != TOP_KEYS or any(data[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected model revision or benchmark")
    epoch = data["best_epoch"]
    if type(epoch) not in (int, float) or not 1 <= epoch <= (4 if kind == "small" else 5):
        raise ValueError("Invalid checkpoint epoch")
    scores = data["scores"]
    if set(scores) != {"base", "finetuned"}:
        raise ValueError("Expected only base and fine-tuned results")
    for system in scores.values():
        if set(system) != METRIC_KEYS:
            raise ValueError("Expected aggregate WER and CER only")
        for name in ("wer", "cer"):
            ci = system[name + "_ci"]
            if not isinstance(ci, list) or len(ci) != 2:
                raise ValueError("Expected two confidence bounds")
            values = [system[name], *ci]
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("Expected finite nonnegative error rates")
            if ci[0] > ci[1]:
                raise ValueError("Reversed confidence interval")


def check_snapshot(folder: Path, kind: str, expected_digest: str) -> None:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "whisper" or config.get("d_model") != {"small": 768, "turbo": 1280}[kind]:
        raise ValueError("Wrong Whisper architecture")
    check_metrics(kind, json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
    with (folder / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_digest or digest not in (folder / "README.md").read_text(encoding="utf-8"):
        raise ValueError("Weights do not match the release digest and model card")


def check_inference(folder: Path, audio: Path) -> None:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from az_common import read_wav16

    samples = read_wav16(audio)
    if not 8000 <= len(samples) <= 480000:
        raise ValueError("Use a spoken test clip of 0.5 to 30 seconds")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(folder, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        folder, dtype=dtype, use_safetensors=True, local_files_only=True
    ).to(device).eval()
    features = processor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    with torch.inference_mode():
        ids = model.generate(
            features.input_features.to(device, dtype=dtype), attention_mask=features.attention_mask.to(device),
            language="az", task="transcribe", num_beams=5, do_sample=False, max_new_tokens=220,
        )
    if not processor.batch_decode(ids, skip_special_tokens=True)[0].strip():
        raise RuntimeError("Empty transcription")


def verify(kind: str, revision: str, sha256: str, audio: Path | None = None) -> None:
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Use the full commit SHA and weights SHA-256")
    from huggingface_hub import HfApi, snapshot_download

    repo = REPOS[kind]
    info = HfApi(token=True).model_info(repo, revision=revision, files_metadata=True)
    if not info.private or info.sha != revision:
        raise ValueError("Repository privacy or revision mismatch")
    check_files({entry.rfilename for entry in info.siblings})
    weights = next(entry for entry in info.siblings if entry.rfilename == "model.safetensors")
    if not weights.size or weights.size <= 400_000_000:
        raise ValueError("Missing full model weights")
    folder = Path(snapshot_download(repo, revision=revision, token=True, allow_patterns=sorted(ALLOW)))
    check_snapshot(folder, kind, sha256)
    if audio is not None:
        check_inference(folder, audio)
    print("VERIFIED", kind, info.sha, sha256, weights.size, "inference" if audio else "files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=REPOS)
    parser.add_argument("revision")
    parser.add_argument("sha256")
    parser.add_argument("--audio", type=Path, help="Local 16 kHz mono PCM16 WAV")
    args = parser.parse_args()
    verify(args.kind, args.revision, args.sha256, args.audio)
