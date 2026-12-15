# Azerbaijani phone transcription

[Open AzSpeech AI](https://huggingface.co/spaces/esmirammmdli/azspeech-ai) and sign in to the app. The model selector applies to both file uploads and microphone input. The existing default is unchanged.

## Esmira’s two private releases · 15 December 2026

The code and aggregate scores are public. The linked model snapshots require permission to read the private Hugging Face repositories. Small updates the entire encoder and decoder. Turbo includes the selected LoRA adapter merged into its base weights.

| Release | Best epoch | Base WER | Final WER | Base CER | Final CER |
|---|---:|---:|---:|---:|---:|
| [Whisper Small Full](https://huggingface.co/esmirammmdli/whisper-az-phone-small-v1/tree/3b85d5ce6c5bae50fecd1a26b81305107751f00f) | 2 | 50.93% | 29.57% | 30.77% | 15.88% |
| [Whisper Turbo LoRA](https://huggingface.co/esmirammmdli/whisper-az-phone-turbo-v1/tree/41757e1228d4699e2a93579db20c0fcda5b7dfd2) | 3 | 38.08% | 31.89% | 19.75% | 15.61% |

The split contains 392 training clips, 42 validation clips and 46 test clips. No call crosses splits. The best epoch minimizes validation WER. Test scores use 1,728 reference words and beam size 5. Lower is better. Only seven calls contribute to the test results, so these estimates may vary on other calls.

Each model card records the pinned base and SHA-256 digest. The adjacent `metrics.json` includes 95% bootstrap intervals computed by resampling calls. The [training and evaluation scripts](training/phone_asr/) document the export process.

## Run locally

Use Python 3.11 or 3.12, FFmpeg, PyTorch and the corresponding torchaudio build. Sign in with a Hugging Face account that can read both releases. These PowerShell commands run from the project root.

```powershell
python -m pip install -r requirements.txt transformers==5.3.0
hf auth login
$env:AZSTT_SMALL_MODEL="esmirammmdli/whisper-az-phone-small-v1"
$env:AZSTT_TURBO_MODEL="esmirammmdli/whisper-az-phone-turbo-v1"
$env:AZSTT_ALLOW_SAVE="0"
python app.py
```

On the Space, the two model ID variables use the same values. Only the private `HF_TOKEN` secret is needed to read weights. Keep the app login separate from the Hugging Face token.

## Verify exact revisions

These commands pin the Hub commit and check the downloaded weights against the SHA-256 from the release. For a local inference check, append `--audio` and a 16 kHz mono PCM16 WAV path. The check keeps audio and decoded text local.

```powershell
python training/phone_asr/verify_release.py small 3b85d5ce6c5bae50fecd1a26b81305107751f00f 6a80e14bd25158b51b9e72a1fe8d80a091a87665aacb050b3d4c3bccbf7c9ad4
python training/phone_asr/verify_release.py turbo 41757e1228d4699e2a93579db20c0fcda5b7dfd2 5f0cd38fd51a7a3c17ed8785bd22d3c421504966ec0eb04875e9ea0d0cbed756
```

## Earlier ZIP exports

The original `publish_phone.py` utility validates the original experiment archives by their own hashes. Those archives predate the releases above and have different scores. Use the utility only to reproduce a local export of those earlier runs.

```powershell
python -m pip install peft==0.18.1
python publish_phone.py small Whisper-Small-Full.zip models/small
python publish_phone.py turbo az_asr_lora_v1_results.zip models/turbo
```
