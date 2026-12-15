# Azerbaijani phone ASR · Training and releases

Esmira Məmmədli trained two Whisper models for [AzSpeech AI](https://huggingface.co/spaces/esmirammmdli/azspeech-ai). The [project README](README.md#test-nəticələri) lists the test results and explains how the evaluation differs from [Zarifa’s experiment](whisper-az-ft-v5/README.md).

## Private releases · 15 December 2026

| Model snapshot | Base model | Training method |
| --- | --- | --- |
| [Whisper Small Full](https://huggingface.co/esmirammmdli/whisper-az-phone-small-v1/tree/3b85d5ce6c5bae50fecd1a26b81305107751f00f) | `LocalDoc/azerbaijani-whisper-small` | Update all encoder and decoder parameters. |
| [Whisper Turbo LoRA](https://huggingface.co/esmirammmdli/whisper-az-phone-turbo-v1/tree/41757e1228d4699e2a93579db20c0fcda5b7dfd2) | `LocalDoc/azerbaijani-whisper-turbo` | Train LoRA adapters and merge them into the base model. |

Each model card records the base revision and the SHA-256 digest of the weights. The accompanying `metrics.json` contains aggregate WER and CER with 95% bootstrap intervals computed by resampling calls.

## Use the models locally

Follow the [local setup](README.md#lokal-quraşdırma) through dependency installation. Run these commands from the repository root in PowerShell. Use a Hugging Face account with read access to both snapshots.

```powershell
.\.venv\Scripts\hf.exe auth login
$env:AZSTT_SMALL_MODEL="esmirammmdli/whisper-az-phone-small-v1"
$env:AZSTT_TURBO_MODEL="esmirammmdli/whisper-az-phone-turbo-v1"
$env:AZSTT_ALLOW_SAVE="0"
.\.venv\Scripts\python.exe app.py
```

The selector works for uploads and microphone input. The Space uses the same model IDs and a read-only `HF_TOKEN` secret. The app has its own sign-in.

## Verify the snapshots

Run these checks in the same environment. Each command pins the Hub commit and checks the file list, configuration, aggregate metrics and weights digest. To test inference, append `--audio` followed by the path to a local 0.5–30 second speech sample in 16 kHz mono PCM16 WAV format. The script checks that the model returns text and prints only verification status.

```powershell
.\.venv\Scripts\python.exe training/phone_asr/verify_release.py small 3b85d5ce6c5bae50fecd1a26b81305107751f00f 6a80e14bd25158b51b9e72a1fe8d80a091a87665aacb050b3d4c3bccbf7c9ad4
.\.venv\Scripts\python.exe training/phone_asr/verify_release.py turbo 41757e1228d4699e2a93579db20c0fcda5b7dfd2 5f0cd38fd51a7a3c17ed8785bd22d3c421504966ec0eb04875e9ea0d0cbed756
```

## Reproduce the training run

The [private Kaggle notebook](https://www.kaggle.com/code/esmirammmdli/az-asr-small-full-and-turbo-lora) ran the [training scripts](training/phone_asr/) in two processes, each using one T4 GPU.

1. Use Python 3.11 or 3.12 with CUDA-enabled PyTorch. From the repository root, run `python -m pip install -r training/phone_asr/requirements-train.txt` once in the training environment.
2. In a private workspace, put `audio/`, `train.csv`, `val.csv`, `test.csv` and `domain_terms.lex` beside the scripts in `training/phone_asr/`. Each CSV uses the columns `audio,text,category,group,dur_s,split`. Keep these inputs out of Git.
3. Use the fixed split of 392 training, 42 validation and 46 test clips. Keep each call in one split. Select the checkpoint with the lowest validation WER, then evaluate on the held-out calls with beam size 5. Report the scores from the new run.

The standalone [runner](training/phone_asr/az_phone_run.py) writes to `/kaggle/working/small` or `/kaggle/working/turbo`. These directories can include reports with per-call details. **Keep the raw output private.** The notebook redirected intermediate results to temporary storage and saved only the verified exports in its working directory.

## Export and publish a new run

Run the commands below from `training/phone_asr/`. Replace each input path with a completed run containing `run.json`, `summary.json` and `merged/`. Choose a new directory for each export.

```bash
python prepare_model.py small /path/to/small /new/export/small
python prepare_model.py turbo /path/to/turbo /new/export/turbo
```

[prepare_model.py](training/phone_asr/prepare_model.py) checks the pinned training configuration, loads the exported model and writes the model card and aggregate metrics. Keep recordings, transcripts, logs, checkpoints and per-call reports out of the upload.

Give the publishing process a temporary write token scoped to the two private repositories. Pass `HF_PHONE_DEPLOY_TEMP` from Kaggle Secrets into the process environment or use Colab Secrets.

```bash
python publish_release.py small /new/export/small
python publish_release.py turbo /new/export/turbo
```

[publish_release.py](training/phone_asr/publish_release.py) rejects unexpected files, public destinations and mismatched hashes. It checks the uploaded size and digest at the committed revision. Verify both downloads using the new commit IDs and hashes, then revoke the temporary token.

## Earlier ZIP exports

The original `publish_phone.py` utility validates the original experiment archives by their own hashes. Those archives predate the releases above and have different scores. Use the utility only to reproduce a local export of those earlier runs.

```powershell
python -m pip install peft==0.18.1
python publish_phone.py small Whisper-Small-Full.zip models/small
python publish_phone.py turbo az_asr_lora_v1_results.zip models/turbo
```
