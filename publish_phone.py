"""Prepare a tested phone model, then optionally publish to a new private Hub repo."""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SMALL_SHA = "7c4d278cc45b3e104f6b471069db12e499bb6b889fb02240f61239646332beec"
TURBO_ARCHIVE_SHA = "872c403b734ffb00d77befd8223d113a1dd022344cb9828bd114d18f195864b8"
TURBO_REVISION = "88bbcb59a5a37b4f73a394e431028691ab436b8a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(kind, source, work):
    base = "LocalDoc/azerbaijani-whisper-" + kind
    if kind == "turbo" and digest(source) != TURBO_ARCHIVE_SHA:
        raise ValueError("Expected the original lora_v1 results archive")
    with zipfile.ZipFile(source) as archive:
        if kind == "small":
            folder = work / "model"
            for name in ("model.safetensors", "config.json", "generation_config.json",
                         "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
                archive.extract("model/" + name, work)
            if digest(folder / "model.safetensors") != SMALL_SHA:
                raise ValueError("Unexpected Small weights")
            metrics = "Full fine-tuning. WER 30.15%, CER 16.47%."
        else:
            from peft import PeftModel

            for name in ("adapter_config.json", "adapter_model.safetensors"):
                archive.extract("model/best_adapter/" + name, work)
            original = WhisperForConditionalGeneration.from_pretrained(
                base, revision=TURBO_REVISION, dtype=torch.float32
            )
            merged = PeftModel.from_pretrained(original, work / "model/best_adapter")
            folder = work / "merged"
            merged.merge_and_unload(safe_merge=True).half().save_pretrained(folder)
            WhisperProcessor.from_pretrained(base, revision=TURBO_REVISION).save_pretrained(folder)
            del original, merged
            metrics = "Merged LoRA. WER 32.29%, CER 16.24%."
    WhisperProcessor.from_pretrained(folder, local_files_only=True)
    WhisperForConditionalGeneration.from_pretrained(folder, local_files_only=True, dtype=torch.float16)
    (folder / "README.md").write_text(
        f"---\nlanguage: az\nlibrary_name: transformers\npipeline_tag: automatic-speech-recognition\n"
        f"base_model: {base}\n---\n# Azerbaijani telephone speech · Whisper {kind}\n\n"
        f"{metrics} Evaluated on 46 clips from seven held-out calls with beam size 5.\n",
        encoding="utf-8",
    )
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["small", "turbo"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    with tempfile.TemporaryDirectory() as temp:
        folder = prepare(args.kind, args.archive, Path(temp))
        shutil.copytree(folder, args.output)
    if args.publish:
        api = HfApi()
        repo = api.whoami()["name"] + "/whisper-az-phone-" + args.kind + "-v1"
        api.create_repo(repo, private=True, exist_ok=False)
        commit = api.upload_folder(repo_id=repo, folder_path=args.output)
        info = api.model_info(repo, revision=commit.oid, files_metadata=True)
        weights = next(f for f in info.siblings if f.rfilename == "model.safetensors")
        if not weights.lfs or weights.lfs.sha256 != digest(args.output / weights.rfilename):
            raise RuntimeError("Hub checksum mismatch")
        print(commit.commit_url)


if __name__ == "__main__":
    main()
