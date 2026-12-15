# AzSpeech AI · Azərbaycan dilində səsdən mətnə

AzSpeech AI Azərbaycan dilində danışığı, o cümlədən telefon zənglərini mətnə çevirir. Fayl yükləyin və ya mikrofondan səs yazın. Transkripti tətbiqdə redaktə edib `.txt` formatında endirə bilərsiniz.

[**Tətbiqi aç**](https://huggingface.co/spaces/esmirammmdli/azspeech-ai) · [Esmiranın modelləri](PHONE_MODELS.md) · [Zərifənin təcrübəsi](whisper-az-ft-v5/README.md) · [Lokal quraşdırma](#lokal-quraşdırma)

<details>
<summary>English overview</summary>

AzSpeech AI transcribes Azerbaijani speech from uploaded audio or a microphone. The Gradio app supports model selection, transcript editing and text export. The hosted app requires a login.

Esmira Mammadli developed the application and evaluated full fine-tuning of Whisper Small and LoRA adaptation of Whisper Turbo on a shared test set. Zarifa Musayeva developed a separate Whisper Small experiment with audio augmentation and number recognition evaluation. The two studies use different test clips and normalization rules. Their scores cannot establish an overall ranking.

See the [release notes](PHONE_MODELS.md) for reproducible model checks and the [separate experiment](whisper-az-ft-v5/) for Zarifa’s methodology. The original recordings and transcripts are private.

</details>

## Komanda və töhfələr

| Müəllif | Görülən iş | Kod |
| --- | --- | --- |
| [Esmira Məmmədli](https://github.com/EsmiraMammadli) | Gradio tətbiqi, audionun emalı, nitqin aşkarlanması, Whisper Small Full və Turbo LoRA modellərinin təlimi, qiymətləndirilməsi və Hugging Face-ə yerləşdirilməsi | [Tətbiq](app.py) · [Audio emalı](src/) · [Təlim və test](training/phone_asr/) |
| [Zərifə Musayeva](https://github.com/ZarifaMusayeva) | Whisper Small üçün ayrıca fine-tuning təcrübəsi, audio augmentasiyası, sabit test dəsti, beam search və rəqəmlərin tanınmasının qiymətləndirilməsi | [Təlim](whisper-az-ft-v5/fine_tune_v5.py) · [Test manifesti](whisper-az-ft-v5/make_manifest.py) · [Transkripsiya](whisper-az-ft-v5/transcribe_beam.py) |

## Test nəticələri

**WER** sözlər üzrə, **CER** isə simvollar üzrə xəta göstəricisidir. Hər ikisində aşağı nəticə daha yaxşıdır. Cədvəllərdəki göstəricilər test dəstinə aiddir.

### Esmira Məmmədli · Whisper Small Full və Turbo LoRA

Hər iki model eyni məlumat bölgüsü ilə öyrədilib. 392 klip təlim, 42 klip validation, 46 klip isə test üçün ayrılıb. Eyni zəngin hissələri fərqli dəstlərə düşməyib. Test dəsti **7 zəngdən və 1 728 sözdən** ibarətdir. Hər model üçün validation mərhələsində ən aşağı WER göstərən checkpoint seçilib. Testdə beam ölçüsü 5 olub.

| Model | Seçilmiş epoch | Baza WER | Son WER | Baza CER | Son CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Whisper Small Full](training/phone_asr/finetune_whisper_small_full.py) | 2 / 4 | 50,93% | **29,57%** | 30,77% | 15,88% |
| [Whisper Turbo LoRA](training/phone_asr/finetune_whisper.py) | 3 / 5 | 38,08% | 31,89% | 19,75% | **15,61%** |

Small Full modelində encoder və decoder-in bütün parametrləri yenilənib. Turbo modelində LoRA adapterləri öyrədilib və yekun modelə birləşdirilib. Bu testdə Small Full daha az söz xətası, Turbo LoRA isə bir qədər az simvol xətası verib. Testdə cəmi yeddi zəng olduğu üçün bu fərqin başqa zənglərdə də təkrarlanacağına zəmanət yoxdur.

[Model versiyaları və SHA-256 dəyərləri](PHONE_MODELS.md) · [WER və CER hesablanması](training/phone_asr/evaluate_wer_cer.py)

### Zərifə Musayeva · Whisper Small

Zərifə [ayrıca təcrübədə](whisper-az-ft-v5/README.md) `LocalDoc/azerbaijani-whisper-small` modelini təxminən **116 dəqiqəlik** yoxlanmış telefon danışığı ilə 5 epoch ərzində öyrədib (learning rate `1e-5`). Təlim zamanı səsin sürəti və səviyyəsi dəyişdirilib, fon səs-küyü əlavə edilib.

| Sabit test dəsti | Beam ölçüsü | WER | CER | Düzgün tanınan ədədlər |
| --- | ---: | ---: | ---: | ---: |
| 7 zəng · 45 klip · 1 644 söz | 5 | **30,0%** | **14,9%** | **89%** |

Zərifənin hesabatında baza modelinin WER göstəricisi 39–44% aralığındadır. Model istinad mətnlərindəki ədədlərin **89%-ni** tanıyıb. Bu ölçüdə ədədlərin cümlədəki sırası nəzərə alınmır.

> **Nəticələri necə müqayisə etməli?** İki təcrübədə klip sayı və mətnin normallaşdırılması fərqlidir. Esmiranın qiymətləndirməsində ədədlər sözlə yazılır. Zərifənin qiymətləndirməsində say sözləri rəqəmlərə çevrilir və lüğətdəki bəzi yazılış variantları eyniləşdirilir. Üç modeli sıralamaq üçün hamısını eyni test faylları və eyni [qiymətləndirmə skripti](evaluation/evaluate.py) ilə ölçmək lazımdır.

## Tətbiqdən istifadə

1. [AzSpeech AI](https://huggingface.co/spaces/esmirammmdli/azspeech-ai) tətbiqinə daxil olun. Model menyusunda əsas modeli və ya Esmiranın iki modelindən birini seçin.
2. **Audio fayl yüklə** və ya **Səs yaz** bölməsindən istifadə edib **Mətnə çevir** düyməsinə basın.
3. Nəticəni yoxlayın, lazım olan düzəlişləri edin və mətni endirin. Telefon nömrələrini, qiymətləri, şəxs və yer adlarını orijinal səs yazısı ilə tutuşdurun.

[FFmpeg](src/audio_processing.py) audionu 16 kHz mono formata çevirir. [Silero VAD](src/vad.py) nitq olan hissələri müəyyən edir. [Whisper](src/asr_model.py) uzun yazıları 28 saniyəyədək hissələrlə emal edir. Tətbiq mətnlə birlikdə audio müddətini, emal vaxtını və istifadə olunmuş modeli göstərir.

## Lokal quraşdırma

Python 3.11 və ya 3.12, Git və FFmpeg tələb olunur. Aşağıdakı əmrlər Windows PowerShell üçündür.

```powershell
git clone https://github.com/EsmiraMammadli/Azerbaijani-Speech-Transcription.git
Set-Location Azerbaijani-Speech-Transcription
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchaudio==2.9.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt transformers==5.3.0
$env:AZSTT_ALLOW_SAVE="0"
.\.venv\Scripts\python.exe app.py
```

Brauzerdə [127.0.0.1:7860](http://127.0.0.1:7860) ünvanını açın. İlk istifadədə əsas model `LocalDoc/azerbaijani-whisper-turbo` endirilir. Özəl modellərə girişiniz varsa, [qoşulma və yoxlama təlimatını](PHONE_MODELS.md) izləyin.

## Məxfilik və təkrar yoxlama

- **Açıq materiallar** kod, təcrübə qeydləri, ümumi nəticələr, model identifikatorları və test qruplarının şərti adlarıdır. [Nümunə manifest](evaluation_manifest.example.csv) fayl strukturunu göstərir.
- **Özəl materiallar** zəng yazıları, istinad mətnləri, ayrı-ayrı kliplərin transkriptləri və Esmiranın iki modelinin çəkiləridir. Təlim məlumatları GitHub reposuna daxil edilməyib.
- Tokenləri və parolları mühit dəyişənlərində və ya platformanın **Secrets** bölməsində saxlayın. Real audio, transkript və qiymətləndirmə çıxışlarını Git-ə əlavə etməyin.

Yoxlama skriptinin testlərini model çəkilərini endirmədən işə salmaq üçün bu əmri layihənin kök qovluğunda icra edin.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s training/phone_asr -p "test_verify_release.py" -v
```
