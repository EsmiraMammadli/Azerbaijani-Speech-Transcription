"""AzSpeech AI — audio yüklə + səs yaz → (VAD) → Azərbaycan dilində mətn.

Səs-küy azaltma istifadəçiyə göstərilmir (ölçmə nəticəsinə görə fayda vermədi); həmişə "off" işləyir.
«Səs yaz» tabında istəyə görə: yazını test dəstinə saxlamaq (data\\audio + data\\ref şablonu).
"""
from __future__ import annotations

import logging
import os
from threading import Lock

import gradio as gr

import config
from src.asr_model import ASRError
from src.audio_processing import AudioError
from src.recordings import save_for_evaluation
from src.transcription_pipeline import transcribe_azerbaijani
from src.utils import cleanup_old_temp, setup_logging, write_transcript_txt, write_transcript_txt_to
from src.vad import load_vad

setup_logging()
logger = logging.getLogger(__name__)

NOISE_MODE = "off"   # sabit: səs-küy azaltma istifadəçi üçün söndürülüb


_inference_lock = Lock()
DEFAULT_CHOICE = next(iter(config.MODEL_CHOICES))


def _transcribe(audio_path: str | None, choice: str):
    """Hər iki tab üçün ortaq emal. Xətaları istifadəçiyə uyğun mesajla göstərir."""
    if not audio_path:
        raise gr.Error("Audio seçilməyib. Fayl yükləyin və ya səs yazın.")
    cleanup_old_temp()
    try:
        if choice not in config.MODEL_CHOICES:
            raise ASRError("Model seçimi yanlışdır.")
        with _inference_lock:
            r = transcribe_azerbaijani(audio_path, NOISE_MODE, model_id=config.MODEL_CHOICES[choice])
    except (AudioError, ASRError) as e:
        raise gr.Error(str(e))
    except Exception:
        logger.exception("Gözlənilməz xəta")   # mətn loglanmır, yalnız xəta izi
        raise gr.Error("Emal zamanı gözlənilməz xəta baş verdi. Terminaldakı jurnala baxın.")
    if not r.text:
        raise gr.Error("Nitq aşkar edilmədi. Daha aydın və ya daha yüksək səslə cəhd edin.")
    for w in r.warnings:
        gr.Warning(w)
    return r


def _format(r):
    info = (
        f"Audio müddəti: {r.audio_duration_s:.1f} s · Aşkar edilən nitq: {r.speech_duration_s:.1f} s · "
        f"Emal vaxtı: {r.processing_time_s:.1f} s · RTF: {r.real_time_factor:.2f} · Cihaz: {r.device}\n\n"
        f"Model: {r.model_id}"
    )
    return r.text, info, write_transcript_txt(r.text)


def run_upload(audio_path: str | None, choice: str = DEFAULT_CHOICE):
    r = _transcribe(audio_path, choice)
    return (*_format(r), "")


def run_mic(audio_path: str | None, save: bool, category: str, choice: str = DEFAULT_CHOICE):
    r = _transcribe(audio_path, choice)
    saved_msg = ""
    if save and config.ALLOW_SAVE_RECORDINGS:
        try:
            rec_id = save_for_evaluation(audio_path, r.text, category)
            saved_msg = (
                f"✅ Test dəstinə saxlanıldı: **{rec_id}**  \n"
                f"Audio: `data\\audio\\{rec_id}.*` · Referans şablonu: `data\\ref\\{rec_id}.txt`  \n"
                f"Referans faylındakı mətn hələ MODELİN mətnidir: audionu dinləyib düzəltməsəniz ölçmə yanlış olar."
            )
        except Exception:
            logger.exception("Yazını saxlamaq alınmadı")
            saved_msg = "⚠️ Yazını saxlamaq alınmadı. Terminaldakı jurnala baxın."
    return (*_format(r), saved_msg)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title=config.APP_TITLE, delete_cache=(3600, 3600)) as demo:
        gr.Markdown(f"# {config.APP_TITLE}")
        choice = gr.Dropdown(choices=list(config.MODEL_CHOICES), value=DEFAULT_CHOICE,
                             label="Model", visible=len(config.MODEL_CHOICES) > 1)
        with gr.Tabs():
            with gr.Tab("Audio fayl yüklə"):
                up = gr.Audio(sources=["upload"], type="filepath", label="Audio fayl yüklə")
                up_btn = gr.Button("Mətnə çevir", variant="primary")
            with gr.Tab("Səs yaz"):
                mic = gr.Audio(sources=["microphone"], type="filepath", label="Səs yaz")
                if config.ALLOW_SAVE_RECORDINGS:
                    with gr.Row():
                        save = gr.Checkbox(value=False, label="Bu yazını test dəstinə saxla (yalnız ölçmə üçün, tətbiqi işlədən şəxsin kompüterində qalır)")
                        category = gr.Dropdown(config.RECORDING_CATEGORIES, value=config.DEFAULT_RECORDING_CATEGORY,
                                               label="Kateqoriya")
                else:
                    save = gr.State(False)
                    category = gr.State(config.DEFAULT_RECORDING_CATEGORY)
                mic_btn = gr.Button("Mətnə çevir", variant="primary")

        out_text = gr.Textbox(label="Nəticə", lines=10, interactive=True, show_copy_button=True)
        out_info = gr.Markdown()
        out_saved = gr.Markdown()
        out_file = gr.File(label="Mətni yüklə (.txt) — redaktə etdiyiniz mətn yazılır")
        txt_path = gr.State(None)

        def sync_txt(text: str, path: str | None):
            """Mətn dəyişəndə (model və ya istifadəçi redaktəsi) .txt faylını yeniləyir."""
            if not text or not text.strip():
                return None, path
            p = write_transcript_txt_to(text, path)
            return p, p

        outputs = [out_text, out_info, out_file, out_saved]
        up_btn.click(run_upload, inputs=[up, choice], outputs=outputs)
        mic_btn.click(run_mic, inputs=[mic, save, category, choice], outputs=outputs)
        out_text.change(sync_txt, inputs=[out_text, txt_path], outputs=[out_file, txt_path], show_progress="hidden")
    return demo


if __name__ == "__main__":
    load_vad()

    share = os.environ.get("AZSTT_SHARE", "0") == "1"

    user = os.environ.get("AZSTT_USER")
    pwd = os.environ.get("AZSTT_PASS")

    if share and (not user or not pwd):
        raise RuntimeError(
            "Public link ucun AZSTT_USER ve AZSTT_PASS teyin edin."
        )

    demo = build_ui()

    demo.queue().launch(
        server_name=os.environ.get("AZSTT_HOST", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"),
        server_port=7860,
        share=share,
        auth=(user, pwd) if user and pwd else None,
        show_error=False,
    )