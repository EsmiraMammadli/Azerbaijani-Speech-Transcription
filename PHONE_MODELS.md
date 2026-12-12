# Azerbaijani phone transcription

Use Python 3.11 or 3.12 with FFmpeg, PyTorch and matching torchaudio.
Install the app dependencies and the tested model libraries. Sign in with a Hugging Face account that can create repositories before using --publish.

```powershell
python -m pip install -r requirements.txt transformers==5.3.0 peft==0.18.1
hf auth login
python publish_phone.py small Whisper-Small-Full.zip models/small --publish
python publish_phone.py turbo az_asr_lora_v1_results.zip models/turbo --publish
$env:AZSTT_SMALL_MODEL="models/small"
$env:AZSTT_TURBO_MODEL="models/turbo"
python app.py
```

Omit --publish for a local export. Use the original archives from the evaluation runs. Each upload creates a new private model under the signed-in account. Each output directory must be new. If upload fails after repository creation, check its contents and retry the prepared folder with hf upload under the same account.

For a hosted app, set AZSTT_SMALL_MODEL and AZSTT_TURBO_MODEL to the corresponding Hub repository IDs. Use a read-only HF_TOKEN secret for private models. The existing default stays selected. AZSTT_MODEL_ID sets that default. Choose either Esmira model from the dropdown for file or microphone input. Keep call recordings, manifests, transcripts, and credentials out of Git.
