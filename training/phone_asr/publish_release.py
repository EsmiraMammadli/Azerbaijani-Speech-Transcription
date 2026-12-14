"""Publish a completed, sanitized phone-ASR export to its private model repo.

Call prepare_model.py and write aggregate-only metrics.json before publishing.
Credentials are read from HF_PHONE_DEPLOY_TEMP (environment or Colab Secrets).
Nothing in this script uploads raw audio, transcripts, training/evaluation logs,
manifests, optimizer checkpoints, or credentials.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

REPOS = {
    "small": "esmirammmdli/whisper-az-phone-small-v1",
    "turbo": "esmirammmdli/whisper-az-phone-turbo-v1",
}
ALLOW = {
    "model.safetensors", "config.json", "generation_config.json",
    "processor_config.json", "preprocessor_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "normalizer.json", "README.md", "metrics.json",
}
REQUIRED = {"model.safetensors", "config.json", "tokenizer_config.json", "README.md", "metrics.json"}
METRIC_KEYS = {"wer", "cer", "wer_ci", "cer_ci"}
TOP_KEYS = {
    "base_revision", "train_clips", "val_clips", "test_clips", "test_calls",
    "reference_words", "beams", "seed", "best_epoch", "scores",
}


def validate_release(release: Path):
    files = list(release.iterdir())
    names = {p.name for p in files}
    if not REQUIRED <= names <= ALLOW or any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Export must contain only the allowed model files.")
    metrics = json.loads((release / "metrics.json").read_text(encoding="utf-8"))
    if set(metrics) != TOP_KEYS or set(metrics["scores"]) != {"base", "finetuned"}:
        raise ValueError("Expected aggregate metrics only.")
    if any(set(scores) != METRIC_KEYS for scores in metrics["scores"].values()):
        raise ValueError("Unexpected or per-recording evaluation fields.")
    if (metrics["train_clips"], metrics["val_clips"], metrics["test_clips"],
            metrics["test_calls"], metrics["reference_words"]) != (392, 42, 46, 7, 1728):
        raise ValueError("Unexpected benchmark split.")
    weights = release / "model.safetensors"
    if weights.stat().st_size <= 400_000_000:
        raise ValueError("Expected completed model weights, not a smoke test or LFS pointer.")
    with weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest not in (release / "README.md").read_text(encoding="utf-8"):
        raise ValueError("Model card does not match the weights SHA-256.")
    return sorted(names), digest, weights.stat().st_size


def get_token():
    token = os.environ.get("HF_PHONE_DEPLOY_TEMP")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_PHONE_DEPLOY_TEMP")
        except Exception:
            raise RuntimeError("Set the temporary scoped token in Colab Secrets or the environment.") from None
    if not token:
        raise RuntimeError("Temporary scoped token is missing.")
    return token


def publish_release(kind: str, release: Path):
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, hf_hub_download
    files, digest, size = validate_release(release)
    token = get_token()
    repo = REPOS[kind]
    api = HfApi(token=token)
    if not api.model_info(repo).private:
        raise RuntimeError("Refusing to upload to a non-private model repository.")
    commit = api.upload_folder(
        repo_id=repo, repo_type="model", folder_path=release,
        allow_patterns=files, commit_message="Deploy verified phone ASR model and aggregate metrics",
    )
    info = api.model_info(repo, revision=commit.oid, files_metadata=True)
    if not info.private or not {x.rfilename for x in info.siblings} <= ALLOW | {".gitattributes"}:
        raise RuntimeError("Remote repository privacy or file validation failed.")
    meta = get_hf_file_metadata(hf_hub_url(repo, "model.safetensors", revision=commit.oid), token=token)
    if meta.size != size:
        raise RuntimeError("Remote model size does not match the local model.")
    if meta.etag.strip('"') != digest:
        path = Path(hf_hub_download(repo, "model.safetensors", revision=commit.oid, token=token))
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise RuntimeError("Remote weights SHA-256 mismatch.")
    print("PUBLISH_COMPLETE", kind, repo, commit.oid, digest, flush=True)
    return commit.oid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=REPOS)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    publish_release(args.kind, args.release)
