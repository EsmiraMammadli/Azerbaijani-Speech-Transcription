"""Tək/çox audio faylı beam search ilə yazıya çevirir (voice kanalı üçün inferens nümunəsi).
İstifadə: python transcribe_beam.py /content/whisper-az-ft fayl1.wav fayl2.wav [--beams 5]"""
import subprocess, sys
import numpy as np, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

def load_audio(p):
    out = subprocess.run(["ffmpeg", "-nostdin", "-i", p, "-f", "f32le", "-ac", "1", "-ar", "16000", "-loglevel", "error", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
beams = int(sys.argv[sys.argv.index("--beams") + 1]) if "--beams" in sys.argv else 5
if "--beams" in sys.argv: args.remove(str(beams))
model_dir, files = args[0], args[1:]
proc = WhisperProcessor.from_pretrained(model_dir)
model = WhisperForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
for f in files:
    x = proc.feature_extractor(load_audio(f), sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
    with torch.no_grad():
        ids = model.generate(x, num_beams=beams, language="azerbaijani", task="transcribe",
                             no_repeat_ngram_size=6, max_new_tokens=436)
    print(f"{f}: {proc.batch_decode(ids, skip_special_tokens=True)[0].strip()}")
