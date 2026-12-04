# whisper-az-ft-v5 — telefon zəngləri üçün fine-tune olunmuş Whisper-small

Baza: `LocalDoc/azerbaijani-whisper-small`, ~116 dəq. yoxlanmış zəng yazısı ilə fine-tune (5 epoxa, lr 1e-5, augmentasiya).
Çəkilər (~0.5–1 GB) burada YOXDUR (GitHub limiti 100 MB). Onlar Hugging Face-dədir: `HF_MODEL_ID` (komanda yoldaşı doldurur).

## Nəticə (sabit test: 7 zəng, 45 yazı, 1644 söz; beam=5)
| WER | CER | rəqəm | 
|---|---|---|
| 30.0 | 14.9 | 89% |

Müqayisə: baza model 39–44 WER. Test zəngləri training-ə girmir (`test_groups.txt`).
Qeyd: WER bizim normallaşdırma ilə (say sözləri rəqəmə çevrilir, lüğət variantları bərabərdir) hesablanıb;
bu layihənin `normalize_azerbaijani.py`-si ilə rəqəm bir qədər fərqli çıxa bilər, ona görə iki modeli MÜTLƏQ eyni evaluate.py ilə ölçün.

## Bu layihədə müqayisə (mövcud kodla, kodu dəyişmədən)
```
# 1) modeli HF-dən çəkməyi yoxlayın; config.py MODEL_ID-ni env-dən oxuyur
set AZSTT_MODEL_ID=Zarifamsyv/whisper-az-ft-v5         (PowerShell: $env:AZSTT_MODEL_ID="<HF_MODEL_ID>")

# 2) test manifestini düzəldin (all_audios qovluğu lazımdır)
python whisper-az-ft-v5/make_manifest.py <all_audios yolu>

# 3) hər modeli eyni manifestdə ölçün
python evaluation/evaluate.py --manifest manifest_phone_test.csv --split test --final
```
Müqayisə üçün `AZSTT_MODEL_ID`-ni dəyişib (məs. `LocalDoc/azerbaijani-whisper-turbo`) 3-cü addımı təkrarlayın.
`config.py`-də NUM_BEAMS=5 artıq var, bu modeldə də beam=5 istifadə olunur.

## Fayllar
- `fine_tune_v5.py` — təlim (Colab, T4). `python fine_tune_v5.py all_audios`
- `compare_models.py` — modelləri eyni testdə ölçür (`--beams 5`)
- `transcribe_beam.py` — tək fayl üçün inferens nümunəsi
- `make_manifest.py` — test dəstini bu layihənin evaluate.py formatına çevirir
- `test_groups.txt` — sabit test zəngləri
- `domain_terms_extra.lex` — əlavə domen lüğəti (yoxlanmamışdır, `#?` sətirləri qeyri-dəqiqdir)

## Bilinən zəiflik
`paputu`, `dörd göz`, `karobka`, ad və yer adları; telefon nömrələri/qiymətlər səhv ola bilər (107 → 170). Botda təsdiq mütləqdir.

## Gizlilik
Audio və mətnlər şəxsi məlumat (telefon, ad, ünvan) ehtiva edir. Onları GitHub-a qoymayın (`data/` .gitignore-dadır).
Tokenləri (HF_TOKEN və s.) kodda deyil, mühit dəyişənlərində saxlayın.
