"""
LocalDoc/azerbaijani-whisper-small modelini öz zəng yazılarınızla fine-tune edir (Colab, T4 GPU). Versiya 5: v4-ün işləyən resepti (5 epoxa, validasiyasız, SON epoxa saxlanır) + final qiymətləndirmədə greedy və beam müqayisəsi.
İstəyə görə: --val-frac 0.1 (validasiya + early stopping), --oversample 2 (domen sözlərini təkrarla).

Quraşdırma:
    !pip install -q transformers accelerate

İstifadə:
    !python fine_tune_v5.py all_audios                    # yalnız yoxlanmış (#TODO-suz) yazılarla
    !python fine_tune_v5.py all_audios all                # #TODO olanlar da training-ə daxil
    !python fine_tune_v5.py all_audios --epochs 6 --lr 2e-5
    !python fine_tune_v5.py all_audios --no-aug           # audio augmentasiyasız (müqayisə üçün)
    !python fine_tune_v5.py all_audios --freeze-encoder   # yalnız dekoderi öyrət (təcrübə üçün)

Domen lüğəti: domain_terms.lex faylı (cari qovluqda və ya Drive-da) varsa, "Domen terminləri" metriki də çıxır:
doğru mətndəki sahə sözlərinin (karobka, paputu, qruzçik, dörd göz ...) neçə faizi modelin nəticəsində də var.
Lüğətdəki variantlar (poputu = paputu) WER/CER-də də bərabər sayılır.
    !python fine_tune_v5.py all_audios --terms-report     # sözlərin mətnlərdə hansı yazılışlarla keçdiyini göstərir

v1-dən fərqlər:
  - Audio augmentasiyası (sürət, ucalıq, küy): kiçik data ilə overfit-i azaldır, səs-küylü zənglərə davamlılıq verir.
  - "Rəqəm düzgünlüyü" metriki (num_acc): rəqəmlərin neçə faizi düz tanınıb (qiymət, ton, saat üçün vacibdir).
  - Hər yazı üçün ayrıca səhv faizi və ən pis 5 yazının siyahısı.
  - Hər işə salmanın nəticəsi experiments.csv-yə yazılır (təcrübələri müqayisə etmək üçün).
  - Drive qoşulubsa, model və nəticələr avtomatik Drive-a kopyalanır.
  - Checkpoint-lər müvəqqəti qovluğa yazılır və sonda silinir (Drive/disk yeri qənaəti), yalnız ən yaxşı model saxlanır.
  - Çox uzun mətnləri (token limiti) və çox qısa audioları avtomatik filtr edir.
  - Log xəbərdarlıqlarının səs-küyü azaldılıb.
"""
import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter

import numpy as np

# ---------- arqumentlər ----------
ap = argparse.ArgumentParser()
ap.add_argument("audio_dir", nargs="?", default="all_audios")
ap.add_argument("mode", nargs="?", default="", help="'all' yazsanız #TODO olan yazılar da training-ə daxil olur")
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--no-aug", action="store_true")
ap.add_argument("--freeze-encoder", action="store_true")
ap.add_argument("--base", default="LocalDoc/azerbaijani-whisper-small")
ap.add_argument("--out-dir", default="",
                help="modelin saxlanacağı qovluq adı (defolt: whisper-az-ft). Başqa baza model sınayanda MÜTLƏQ dəyişin, yoxsa Drive-dakı ən yaxşı modelin üstünə yazılar")
ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (böyük modellərdə --batch 2 --accum 8 kimi)")
ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing: yaddaşa qənaət, bir qədər yavaş")
ap.add_argument("--optim", default="adamw_torch",
                help="adamw_torch (defolt), adafactor (yaddaş az) və ya adamw_bnb_8bit (pip install bitsandbytes)")
ap.add_argument("--test-groups", default="",
                help="test zəngləri, vergüllə: rec01__telefon__01,zeng14__telefon__01,... (boş = defolt)")
ap.add_argument("--list-calls", action="store_true", help="hər zəng üçün yoxlanmış yazı sayını göstərib çıxır")
ap.add_argument("--terms-report", action="store_true",
                help="domen lüğətindəki sözlərin mətnlərdə hansı yazılışlarla keçdiyini göstərib çıxır")
ap.add_argument("--auto-test", type=int, default=0,
                help="testi avtomatik böyüt: təqribən N yoxlanmış test yazısı olana qədər müxtəlif zənglər seç "
                     "(seçim test_groups.txt-ə yazılır və sonrakı işə salmalarda eyni qalır)")
ap.add_argument("--val-frac", type=float, default=0.0,
                help="training zənglərindən validasiya payı (ən yaxşı epoxa BUNA görə seçilir, testə yox). 0 = validasiyasız")
ap.add_argument("--patience", type=int, default=3, help="early stopping: validasiya WER bu qədər epoxa yaxşılaşmasa dayan")
ap.add_argument("--smooth", type=float, default=0.0, help="label smoothing (yeni transformers + Whisper-də xəta verir, ona görə defolt 0)")
ap.add_argument("--oversample", type=int, default=1, help="domen termini olan training yazıları neçə dəfə təkrarlansın (1 = söndür)")
ap.add_argument("--beams", type=int, default=5, help="final test üçün beam search (1 = greedy); həm greedy, həm beam göstərilir")
ARGS = ap.parse_args()

AUDIO_DIR = ARGS.audio_dir
INCLUDE_TODO = ARGS.mode.lower() == "all"
BASE_MODEL = ARGS.base
OUT_DIR = ARGS.out_dir or ("whisper-az-ft-v5-all" if INCLUDE_TODO else "whisper-az-ft-v5")
TMP_DIR = "ckpt_tmp"
DRIVE_DIR = "/content/drive/MyDrive/freight_asr"
# Test zəngləri SABİT saxlanılır ki, yeni data əlavə olunanda da nəticələr müqayisə oluna bilsin.
# Bu zənglərin yazıları training-ə girmir. Boş siyahı verilsə, test təsadüfi seçilir.
DEFAULT_TEST_GROUPS = ["rec01__telefon__01", "zeng16__telefon__01", "zeng14__telefon__01"]
FIXED_TEST_GROUPS = list(DEFAULT_TEST_GROUPS)   # init_test_groups() main()-də yenidən təyin edir
TEST_GROUPS_FILE = "test_groups.txt"
TEST_FRACTION = 0.15
SEED = 42
EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")
MIN_SECONDS = 0.3
MAX_LABEL_TOKENS = 440


# ======================= təmiz funksiyalar (torch tələb etmir) =======================
def load_audio(path):
    cmd = ["ffmpeg", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1",
           "-ar", "16000", "-loglevel", "error", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


_UNITS = {"bir": 1, "iki": 2, "üç": 3, "dörd": 4, "beş": 5, "altı": 6, "yeddi": 7, "səkkiz": 8, "doqquz": 9}
_TENS = {"on": 10, "iyirmi": 20, "otuz": 30, "qırx": 40, "əlli": 50, "altmış": 60, "yetmiş": 70, "səksən": 80, "doxsan": 90}
_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+")


def _parse_number(tokens, i):
    """tokens[i:]-dən başlayan Azərbaycan sayını (məs. 'iyirmi beş', 'iki yüz əlli') oxuyur. (dəyər, sonrakı indeks)"""
    total = cur = 0
    last = None
    j = i
    while j < len(tokens):
        t = tokens[j]
        if t in _UNITS:
            if last == "unit":
                break
            cur += _UNITS[t]
            last = "unit"
        elif t in _TENS:
            if last in ("unit", "tens"):
                break
            cur += _TENS[t]
            last = "tens"
        elif t == "yüz":
            if last == "unit" and cur < 10:
                cur *= 100
            elif last is None:
                cur = 100
            else:
                break
            last = "hundred"
        elif t == "min":
            if last == "thousand":
                break
            total += (cur if last is not None else 1) * 1000
            cur = 0
            last = "thousand"
        else:
            break
        j += 1
    return (total + cur, j) if j > i else (None, i)


def _base_tokens(text):
    """(Lüğətsiz) normallaşdırma: kiçik hərf (az), durğu yoxdur, say sözləri rəqəmə çevrilir
    ('üç ton' == '3 ton', 'iyirmi beş' == '25'), '3.0' == '3'."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    toks = _TOKEN.findall(text)
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t[0].isdigit():
            t = t.replace(",", ".")
            if "." in t:
                t = t.rstrip("0").rstrip(".")
            out.append(t)
            i += 1
            continue
        val, j = _parse_number(toks, i)
        if val is not None:
            out.append(str(val))
            i = j
        else:
            out.append(t)
            i += 1
    return out


# ----- domen lüğəti (domain_terms.lex) -----
_VARIANT = {}   # tək sözlü variant -> əsas yazılış (WER/CER-də yazılış fərqini bərabərləşdirir)
_TERMS = []     # (əsas_yazılış, [formalar]) ; forma = normallaşmış token siyahısı. Uzun terminlər əvvəldə.
LEXICON_PATH = None


def tokens_norm(text):
    """Mətni müqayisə üçün normallaşdırır: kiçik hərf (az), durğu yoxdur, say sözləri rəqəmə çevrilir
    ('üç ton' == '3 ton'), '3.0' == '3', domen lüğətindəki variantlar əsas yazılışa çevrilir ('poputu' == 'paputu')."""
    return [_VARIANT.get(t, t) for t in _base_tokens(text)]


def normalize(text):
    return " ".join(tokens_norm(text))


def load_lexicon(path):
    _VARIANT.clear()
    _TERMS.clear()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            canon, rest = line.split(":", 1)
            ctoks = _base_tokens(canon)
            if not ctoks:
                continue
            forms = [ctoks]
            for v in rest.split(","):
                vt = _base_tokens(v)
                if vt:
                    forms.append(vt)
                    if len(vt) == 1 and len(ctoks) == 1 and vt[0] != ctoks[0]:
                        _VARIANT[vt[0]] = ctoks[0]
            _TERMS.append((" ".join(ctoks), forms))
    _TERMS.sort(key=lambda t: -max(len(f) for f in t[1]))


def init_lexicon():
    """domain_terms.lex faylını cari qovluqda və ya Drive-da axtarıb yükləyir."""
    global LEXICON_PATH
    for path in ("domain_terms.lex", os.path.join(DRIVE_DIR, "domain_terms.lex")):
        if os.path.exists(path):
            load_lexicon(path)
            LEXICON_PATH = path
            print(f"Domen lüğəti oxundu: {len(_TERMS)} termin ({path})")
            return True
    print("Domen lüğəti (domain_terms.lex) tapılmadı, domen metriki hesablanmır.")
    return False


def _tok_match(tok, form_tok):
    # şəkilçili formalar da sayılır (karobka -> karobkanın), qısa sözlər (<5 hərf) yalnız tam uyğunluqla
    return tok == form_tok or (len(form_tok) >= 5 and tok.startswith(form_tok))


def term_counts(text):
    """Mətndə lüğətdəki hər terminin neçə dəfə keçdiyini sayır."""
    toks = _base_tokens(text)
    c = Counter()
    i = 0
    while i < len(toks):
        hit = False
        for canon, forms in _TERMS:
            for f in forms:
                n = len(f)
                if i + n <= len(toks) and all(_tok_match(toks[i + k], f[k]) for k in range(n)):
                    c[canon] += 1
                    i += n
                    hit = True
                    break
            if hit:
                break
        if not hit:
            i += 1
    return c


def domain_stats(refs, hyps):
    """(tapılan, cəmi) hər termin üçün: doğru mətndəki terminlərin neçəsi modelin nəticəsində də var."""
    hits, totals = Counter(), Counter()
    for r, h in zip(refs, hyps):
        rc, hc = term_counts(r), term_counts(h)
        for t, n in rc.items():
            totals[t] += n
            hits[t] += min(n, hc.get(t, 0))
    return hits, totals


def domain_acc(refs, hyps):
    if not _TERMS:
        return float("nan"), 0, 0
    hits, totals = domain_stats(refs, hyps)
    tot = sum(totals.values())
    hit = sum(hits.values())
    return (100 * hit / tot if tot else float("nan")), hit, tot


def terms_report():
    """Bütün yoxlanmış mətnlərdə hər terminin hansı yazılışlarla neçə dəfə keçdiyini göstərir (yazılış fərqlərini tapmaq üçün)."""
    surf = {}
    n_files = 0
    for f in sorted(os.listdir(AUDIO_DIR)):
        if not f.endswith(".txt") or not _has_audio(f[:-4]):
            continue
        with open(os.path.join(AUDIO_DIR, f), encoding="utf-8-sig") as fh:
            txt = fh.read().strip()
        if not txt or txt.startswith("#TODO"):
            continue
        n_files += 1
        low = txt.replace("İ", "i").replace("I", "ı").lower()
        for w in re.findall(r"[^\W\d_]+", low):
            for canon, forms in _TERMS:
                if len(forms[0]) != 1:
                    continue
                if any(len(f) == 1 and _tok_match(w, f[0]) for f in forms):
                    d = surf.setdefault(canon, Counter())
                    d[w] += 1
                    break
    print(f"{n_files} yoxlanmış mətndə domen terminləri:\n")
    print(f"{'termin':16s} {'cəmi':>5s}  yazılışlar")
    for canon, d in sorted(surf.items(), key=lambda x: -sum(x[1].values())):
        print(f"{canon:16s} {sum(d.values()):5d}  " + ", ".join(f"{w}:{n}" for w, n in d.most_common()))
    missing = [c for c, _ in _TERMS if c not in surf and " " not in c]
    print(f"\nMətnlərdə heç görünməyən lüğət sözləri ({len(missing)}): " + ", ".join(missing))
    print("\nBir termin bir neçə fərqli yazılışla görünürsə, onları lüğətə variant kimi əlavə edin və ya mətnlərdə eyniləşdirin.")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(refs, hyps):
    e = n = 0
    for r, h in zip(refs, hyps):
        r, h = normalize(r).split(), normalize(h).split()
        e += edit_distance(r, h)
        n += len(r)
    return 100 * e / max(n, 1)


def cer(refs, hyps):
    e = n = 0
    for r, h in zip(refs, hyps):
        r, h = normalize(r), normalize(h)
        e += edit_distance(r, h)
        n += len(r)
    return 100 * e / max(n, 1)


def _nums(text):
    return [t for t in tokens_norm(text) if t[0].isdigit()]


def num_acc(refs, hyps):
    """Doğru mətndəki rəqəmlərin neçə faizi modelin nəticəsində də var (sıra nəzərə alınmır)."""
    hit = tot = 0
    for r, h in zip(refs, hyps):
        rc, hc = Counter(_nums(r)), Counter(_nums(h))
        hit += sum((rc & hc).values())
        tot += sum(rc.values())
    return 100 * hit / tot if tot else float("nan")


def augment(audio, rng):
    """Yüngül augmentasiya: sürət, ucalıq, küy. Mətnin mənasını dəyişmir."""
    a = audio
    if rng.random() < 0.5:
        rate = rng.uniform(0.9, 1.1)
        if len(a) / 16000 / rate < 29.5:
            idx = np.arange(0, len(a), rate)
            a = np.interp(idx, np.arange(len(a)), a).astype(np.float32)
    a = a * 10 ** (rng.uniform(-6, 6) / 20)
    if rng.random() < 0.5:
        snr = rng.uniform(12, 30)
        power = float(np.mean(a ** 2)) + 1e-10
        noise = rng.standard_normal(len(a)).astype(np.float32) * np.sqrt(power / 10 ** (snr / 10))
        a = a + noise
    return np.clip(a, -1.0, 1.0).astype(np.float32)


def _has_audio(base):
    return any(os.path.exists(os.path.join(AUDIO_DIR, base + e)) for e in EXTS)


def group_of(name):
    return name.rsplit("__c", 1)[0] if "__c" in name else name


# ======================= data =======================
def collect():
    items = []
    skipped_long = skipped_todo = skipped_short = 0
    for f in sorted(os.listdir(AUDIO_DIR)):
        if not f.lower().endswith(EXTS):
            continue
        base = os.path.splitext(f)[0]
        txt = os.path.join(AUDIO_DIR, base + ".txt")
        if not os.path.exists(txt):
            continue
        with open(txt, encoding="utf-8-sig") as fh:
            text = " ".join(fh.read().split())
        if not text or text.startswith("[XƏTA"):
            continue
        verified = not text.startswith("#TODO")
        text = text.replace("#TODO", "").strip()
        if not text:
            continue
        if not verified and not INCLUDE_TODO:
            skipped_todo += 1
            continue
        audio = load_audio(os.path.join(AUDIO_DIR, f))
        secs = len(audio) / 16000
        if secs > 29.5:
            skipped_long += 1
            continue
        if secs < MIN_SECONDS:
            skipped_short += 1
            continue
        items.append({"name": base, "group": group_of(base), "audio": audio, "text": text, "verified": verified})
    nv = sum(1 for it in items if it["verified"])
    print(f"Yoxlanmış: {nv} | #TODO (training-də: {len(items) - nv}, atlanan: {skipped_todo}) | "
          f"uzun: {skipped_long}, çox qısa: {skipped_short} (atlandı)")
    return items


def split(items):
    # Test YALNIZ yoxlanmış yazılardan; testə düşən zənglərin #TODO yazıları da training-dən çıxarılır.
    ver = {}
    for it in items:
        if it["verified"]:
            ver.setdefault(it["group"], []).append(it)
    names = sorted(ver)
    random.Random(SEED).shuffle(names)
    if FIXED_TEST_GROUPS:
        test_groups = [g for g in FIXED_TEST_GROUPS if g in ver]
    else:
        test_groups = []
        n_ver = sum(len(v) for v in ver.values())
        target = max(1, int(TEST_FRACTION * n_ver))
        count = 0
        for g in names:
            if count >= target:
                break
            test_groups.append(g)
            count += len(ver[g])
    test = [it for g in test_groups for it in ver[g]]
    train = [it for it in items if it["group"] not in test_groups]
    hours = sum(len(it["audio"]) for it in train) / 16000 / 3600
    print(f"Zəng sayı: {len(set(it['group'] for it in items))} | train: {len(train)} yazı ({hours * 60:.0f} dəq.), "
          f"test: {len(test)} yazı (zənglər: {test_groups})")
    if len(train) < 20:
        print("DİQQƏT: training data çox azdır, nəticə etibarsız ola bilər.")
    if not test:
        sys.exit("Test yazısı yoxdur. FIXED_TEST_GROUPS-dakı zənglərin yoxlanmış yazıları olmalıdır.")
    return train, test, hours


def verified_counts():
    """Hər zəng üçün yoxlanmış (#TODO-suz) yazı sayı. Audio yükləmir, tez işləyir."""
    stats = {}
    for f in sorted(os.listdir(AUDIO_DIR)):
        if not f.endswith(".txt") or not _has_audio(f[:-4]):
            continue
        with open(os.path.join(AUDIO_DIR, f), encoding="utf-8-sig") as fh:
            txt = fh.read().strip()
        if txt and not txt.startswith("#TODO") and not txt.startswith("[XƏTA"):
            g = group_of(f[:-4])
            stats[g] = stats.get(g, 0) + 1
    return stats


def auto_select_test(n):
    """Əsas test zənglərinə əlavə olaraq, evakuasiya (zeng*) və yük daşıma (rec*) zənglərini növbələyərək
    ən azı n yoxlanmış test yazısı olana qədər zəng seçir."""
    stats = verified_counts()
    chosen = [g for g in DEFAULT_TEST_GROUPS if g in stats]
    count = sum(stats[g] for g in chosen)
    rest = [g for g in sorted(stats) if g not in chosen and stats[g] >= 2]
    random.Random(SEED).shuffle(rest)
    pools = [[g for g in rest if not g.startswith("zeng")], [g for g in rest if g.startswith("zeng")]]
    k = 0
    while count < n and (pools[0] or pools[1]):
        pool = pools[k % 2]
        k += 1
        if not pool:
            continue
        g = pool.pop(0)
        chosen.append(g)
        count += stats[g]
    return chosen


def save_test_groups(groups):
    text = "# Sabit test zəngləri (fine_tune_v5.py). Hər sətir bir zəng. Dəyişdirsəniz, nəticələr əvvəlkilərlə müqayisə olunmaz.\n" \
           + "\n".join(groups) + "\n"
    with open(TEST_GROUPS_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    if os.path.isdir(DRIVE_DIR):
        shutil.copy2(TEST_GROUPS_FILE, os.path.join(DRIVE_DIR, TEST_GROUPS_FILE))


def init_test_groups():
    """Test zənglərini təyin edir. Prioritet: --test-groups > --auto-test > test_groups.txt (cari qovluq / Drive) > defolt."""
    global FIXED_TEST_GROUPS
    if ARGS.test_groups.strip():
        FIXED_TEST_GROUPS = [g.strip() for g in ARGS.test_groups.split(",") if g.strip()]
        return
    if ARGS.auto_test:
        FIXED_TEST_GROUPS = auto_select_test(ARGS.auto_test)
        save_test_groups(FIXED_TEST_GROUPS)
        stats = verified_counts()
        total = sum(stats.get(g, 0) for g in FIXED_TEST_GROUPS)
        print(f"Avtomatik test seçildi: {len(FIXED_TEST_GROUPS)} zəng, {total} yoxlanmış yazı. {TEST_GROUPS_FILE}-ə yazıldı "
              f"(sonrakı işə salmalarda avtomatik oxunur).")
        return
    for path in (TEST_GROUPS_FILE, os.path.join(DRIVE_DIR, TEST_GROUPS_FILE)):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                groups = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            if groups:
                FIXED_TEST_GROUPS = groups
                print(f"Test zəngləri {path} faylından oxundu ({len(groups)} zəng).")
                return


def list_calls():
    """Hər zəngdə neçə yoxlanmış / yoxlanmamış yazı olduğunu göstərir (audio yükləmir, tez işləyir)."""
    stats = {}
    for f in sorted(os.listdir(AUDIO_DIR)):
        if not f.endswith(".txt") or not _has_audio(f[:-4]):
            continue
        base = f[:-4]
        with open(os.path.join(AUDIO_DIR, f), encoding="utf-8-sig") as fh:
            txt = fh.read().strip()
        v, t = stats.get(group_of(base), (0, 0))
        stats[group_of(base)] = (v + (0 if txt.startswith("#TODO") else 1), t + (1 if txt.startswith("#TODO") else 0))
    print(f"{'zəng':32s} yoxlanmış  #TODO")
    for g, (v, t) in sorted(stats.items()):
        mark = "   <- TEST" if g in FIXED_TEST_GROUPS else ""
        print(f"{g:32s} {v:9d}  {t:5d}{mark}")
    print("\nTestə əlavə zəng seçmək üçün: --test-groups ad1,ad2,... (yalnız yoxlanmış yazısı olan zənglər)")


# ======================= əsas =======================
def main():
    if not os.path.isdir(AUDIO_DIR):
        sys.exit(f"'{AUDIO_DIR}' qovluğu tapılmadı")
    init_test_groups()
    init_lexicon()
    if ARGS.terms_report:
        terms_report()
        return
    if ARGS.list_calls:
        list_calls()
        return
    import torch
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              WhisperForConditionalGeneration, WhisperProcessor)
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    warnings.filterwarnings("ignore")

    if not os.path.isdir(AUDIO_DIR):
        sys.exit(f"'{AUDIO_DIR}' qovluğu tapılmadı")
    if not torch.cuda.is_available():
        sys.exit("GPU yoxdur. Runtime -> Change runtime type -> T4 GPU seçin.")

    # əvvəlki sessiyalardan təcrübə jurnalını bərpa et
    if os.path.isdir(DRIVE_DIR) and os.path.exists(os.path.join(DRIVE_DIR, "experiments.csv")) \
            and not os.path.exists("experiments.csv"):
        shutil.copy2(os.path.join(DRIVE_DIR, "experiments.csv"), "experiments.csv")

    items = collect()
    train, test, train_hours = split(items)

    processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="azerbaijani", task="transcribe")
    # Bəzi modellər (məs. BuzzASR) float16 saxlanılıb; təlim üçün çəkilər float32 olmalıdır (fp16 autocast üstündən işləyir)
    try:
        model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.float32)
    except TypeError:
        model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    model.generation_config.language = "azerbaijani"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.no_repeat_ngram_size = 6   # sonsuz təkrarın qarşısı
    model.generation_config.max_new_tokens = 436   # 200 idi: ~65 sözdən uzun yazıları kəsirdi (WER-i süni şişirirdi)
    model.config.use_cache = False
    model.config.apply_spec_augment = True              # kiçik data üçün regulyarizasiya
    model.config.mask_time_prob = 0.05
    if ARGS.freeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False
        print("Encoder dondurulub (yalnız dekoder öyrədilir).")

    # çox uzun mətnləri at (Whisper ~448 token limiti)
    before = len(train)
    train = [it for it in train if len(processor.tokenizer(it["text"]).input_ids) <= MAX_LABEL_TOKENS]
    test = [it for it in test if len(processor.tokenizer(it["text"]).input_ids) <= MAX_LABEL_TOKENS]
    if len(train) != before:
        print(f"Token limitinə görə {before - len(train)} yazı atıldı.")

    # ---- validasiya: training zənglərindən ayrı zənglər (test toxunulmaz qalır, epoxa seçimi buna görə olur) ----
    val = []
    if ARGS.val_frac > 0:
        vg = {}
        for it in train:
            if it["verified"]:
                vg.setdefault(it["group"], []).append(it)
        names = sorted(vg)
        random.Random(SEED + 1).shuffle(names)
        target = max(1, int(ARGS.val_frac * sum(len(v) for v in vg.values())))
        chosen, cnt = set(), 0
        for g in names:
            if cnt >= target:
                break
            chosen.add(g)
            cnt += len(vg[g])
        val = [it for it in train if it["group"] in chosen]
        train = [it for it in train if it["group"] not in chosen]
        print(f"Validasiya: {len(val)} yazı ({len(chosen)} zəng) | training: {len(train)} yazı")
    # ---- domen terminləri olan yazıları təkrarla (hər dəfə fərqli augmentasiya ilə) ----
    if ARGS.oversample > 1 and _TERMS:
        extra = [it for it in train if sum(term_counts(it["text"]).values()) > 0]
        train = train + extra * (ARGS.oversample - 1)
        print(f"Domen termini olan {len(extra)} yazı {ARGS.oversample}x təkrarlandı -> training {len(train)} nümunə")

    class SpeechDataset(torch.utils.data.Dataset):
        def __init__(self, items, aug):
            self.items, self.aug = items, aug
            self.rng = np.random.default_rng(SEED)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            it = self.items[i]
            audio = augment(it["audio"], self.rng) if self.aug else it["audio"]
            feats = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
            labels = processor.tokenizer(it["text"]).input_ids
            return {"input_features": feats, "labels": labels}

    start_token = model.config.decoder_start_token_id

    def collate(batch):
        feats = torch.tensor(np.stack([b["input_features"] for b in batch]))
        labels = processor.tokenizer.pad({"input_ids": [b["labels"] for b in batch]}, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == start_token).all().item():
            ids = ids[:, 1:]
        return {"input_features": feats, "labels": ids}

    def compute_metrics(pred):
        ids, lab = pred.predictions, pred.label_ids
        lab = np.where(lab != -100, lab, processor.tokenizer.pad_token_id)
        hyps = processor.batch_decode(ids, skip_special_tokens=True)
        refs = processor.batch_decode(lab, skip_special_tokens=True)
        d_acc, d_hit, d_tot = domain_acc(refs, hyps)
        return {"wer": wer(refs, hyps), "cer": cer(refs, hyps), "num_acc": num_acc(refs, hyps),
                "dom_acc": d_acc, "dom_hit": d_hit, "dom_tot": d_tot}

    train_ds = SpeechDataset(train, aug=not ARGS.no_aug)
    test_ds = SpeechDataset(test, aug=False)
    val_ds = SpeechDataset(val, aug=False) if val else test_ds

    kw = dict(
        output_dir=TMP_DIR,
        per_device_train_batch_size=ARGS.batch,
        per_device_eval_batch_size=ARGS.batch,
        gradient_accumulation_steps=ARGS.accum,
        optim=ARGS.optim,
        gradient_checkpointing=ARGS.grad_ckpt,
        learning_rate=ARGS.lr,
        warmup_steps=max(5, int(0.1 * ARGS.epochs * -(-len(train_ds) // (ARGS.batch * ARGS.accum)))),
        lr_scheduler_type="cosine",
        num_train_epochs=ARGS.epochs,
        weight_decay=0.01,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch" if val else "no",
        save_total_limit=1,
        load_best_model_at_end=bool(val),
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        logging_steps=5,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )
    if ARGS.smooth > 0:
        kw["label_smoothing_factor"] = ARGS.smooth
    if ARGS.grad_ckpt:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    try:
        args = Seq2SeqTrainingArguments(save_only_model=True, **kw)   # optimizer vəziyyətini saxlama: sürətli və kiçik
    except (TypeError, ValueError):
        args = Seq2SeqTrainingArguments(**kw)

    tkw = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
               data_collator=collate, compute_metrics=compute_metrics)
    from transformers import EarlyStoppingCallback
    if val and ARGS.patience > 0:
        tkw["callbacks"] = [EarlyStoppingCallback(early_stopping_patience=ARGS.patience)]
    try:
        trainer = Seq2SeqTrainer(processing_class=processor, **tkw)
    except TypeError:
        trainer = Seq2SeqTrainer(tokenizer=processor.feature_extractor, **tkw)

    print("\n=== Fine-tune-dan ƏVVƏL (baza model) ===")
    base = trainer.evaluate(test_ds)
    print(f"WER {base['eval_wer']:.1f}%  CER {base['eval_cer']:.1f}%  rəqəm düzgünlüyü {base['eval_num_acc']:.0f}%")
    if _TERMS:
        print(f"Domen terminləri: {base['eval_dom_hit']:.0f}/{base['eval_dom_tot']:.0f} ({base['eval_dom_acc']:.0f}%)")

    print(f"\n=== Öyrədilir ({len(train)} yazı, {ARGS.epochs} epoxa, lr {ARGS.lr}, "
          f"augmentasiya {'yox' if ARGS.no_aug else 'bəli'}) ===")
    t0 = time.time()
    trainer.train()
    print(f"Training müddəti: {(time.time() - t0) / 60:.1f} dəq.")

    # epoxa cədvəli
    epochs = [(h["epoch"], h["eval_wer"], h["eval_cer"], h.get("eval_num_acc", float("nan")))
              for h in trainer.state.log_history if "eval_wer" in h and h.get("epoch") is not None]
    best_epoch = (min(epochs, key=lambda x: x[1])[0] if val else (epochs[-1][0] if epochs else None)) if epochs else None
    print("\nEpoxa  | WER   | CER   | rəqəm   (" + ("VAL: ən yaxşı epoxa validasiyaya görə seçilir" if val else "TEST izləmə üçündür; seçim YOXDUR, SON epoxa saxlanır") + ")")
    for e, w_, c_, n_ in epochs:
        mark = "  <- ən yaxşı" if e == best_epoch else ""
        print(f"{e:5.0f}  | {w_:5.1f} | {c_:5.1f} | {n_:4.0f}%{mark}")

    print("\n=== Fine-tune-dan SONRA: TEST (ən yaxşı epoxa, test seçimdə istifadə olunmayıb) ===")
    final = trainer.evaluate(test_ds)   # test YALNIZ burada, bir dəfə
    print(f"WER {final['eval_wer']:.1f}% (əvvəl {base['eval_wer']:.1f}%)")
    print(f"CER {final['eval_cer']:.1f}% (əvvəl {base['eval_cer']:.1f}%)")
    print(f"Rəqəm düzgünlüyü {final['eval_num_acc']:.0f}% (əvvəl {base['eval_num_acc']:.0f}%)")
    if _TERMS:
        print(f"Domen terminləri: {final['eval_dom_hit']:.0f}/{final['eval_dom_tot']:.0f} ({final['eval_dom_acc']:.0f}%) "
              f"(əvvəl {base['eval_dom_hit']:.0f}/{base['eval_dom_tot']:.0f})")

    trainer.save_model(OUT_DIR)
    processor.save_pretrained(OUT_DIR)
    shutil.rmtree(TMP_DIR, ignore_errors=True)   # müvəqqəti checkpoint-ləri sil

    # hər test yazısı üçün nəticə
    model.config.use_cache = True
    model.eval()
    def decode_all(nb):
        hy = []
        for it in test:
            feats = processor.feature_extractor(it["audio"], sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                out = model.generate(feats.to(model.device).to(model.dtype), num_beams=nb)
            hy.append(processor.batch_decode(out, skip_special_tokens=True)[0].strip())
        return hy
    refs_t = [it["text"] for it in test]
    hy_greedy = decode_all(1)
    w_g = wer(refs_t, hy_greedy)
    print(f"\nTEST greedy: WER {w_g:.1f}%")
    hyps = hy_greedy
    if ARGS.beams > 1:
        hy_beam = decode_all(ARGS.beams)
        w_b = wer(refs_t, hy_beam)
        print(f"TEST beam={ARGS.beams}: WER {w_b:.1f}%  ({'daha yaxşı' if w_b < w_g else 'daha pis/eyni'}; fərq <0.5 puandırsa səs-küy sayın)")
        if w_b < w_g:
            hyps = hy_beam
    rows = [[it["name"], round(wer([it["text"]], [h]), 1), it["text"], h] for it, h in zip(test, hyps)]

    with open("results_finetuned.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["fayl", "WER_%", "doğru_mətn", "fine_tune_nəticə"])
        w.writerows(rows)

    if _TERMS:
        hits, totals = domain_stats([r[2] for r in rows], [r[3] for r in rows])
        missed = [(t, hits[t], n) for t, n in totals.items() if hits[t] < n]
        print("\n=== Domen terminləri: qaçırılanlar (tapılan/cəmi) ===")
        if missed:
            for t, h, n in sorted(missed, key=lambda x: x[1] - x[2]):
                print(f"  {t}: {h}/{n}")
        else:
            print("  hamısı tapılıb")
        print(f"  (testdə lüğətdən {len(totals)} fərqli termin, cəmi {sum(totals.values())} işlənmə)")

    print("\n=== Ən pis 5 test yazısı (nəyi yaxşılaşdırmaq lazımdır) ===")
    for name, w_, ref, hyp in sorted(rows, key=lambda r: -r[1])[:5]:
        print(f"\n{name}  (WER {w_}%)\n  doğru : {ref[:300]}\n  model : {hyp[:300]}")

    # təcrübə jurnalı
    header = ["vaxt", "rejim", "train_yazı", "train_dəq", "test_yazı", "epoxa", "lr", "augmentasiya", "encoder_dondurulub",
              "baza_WER", "baza_CER", "baza_rəqəm", "son_WER", "son_CER", "son_rəqəm", "ən_yaxşı_epoxa",
              "baza_domen", "son_domen", "domen_say"]
    r0 = lambda x: "" if x != x else round(x)   # nan -> boş
    row = [time.strftime("%Y-%m-%d %H:%M"), ("all" if INCLUDE_TODO else "verified") + ("" if BASE_MODEL == "LocalDoc/azerbaijani-whisper-small" else f":{BASE_MODEL}"), len(train), round(train_hours * 60),
           len(test), ARGS.epochs, ARGS.lr, not ARGS.no_aug, ARGS.freeze_encoder,
           round(base["eval_wer"], 1), round(base["eval_cer"], 1), r0(base["eval_num_acc"]),
           round(final["eval_wer"], 1), round(final["eval_cer"], 1), r0(final["eval_num_acc"]), best_epoch,
           r0(base.get("eval_dom_acc", float("nan"))), r0(final.get("eval_dom_acc", float("nan"))),
           int(final.get("eval_dom_tot", 0))]
    new = not os.path.exists("experiments.csv")
    with open("experiments.csv", "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerow(row)

    # Drive-a avtomatik kopyalama
    if os.path.isdir(DRIVE_DIR):
        shutil.copytree(OUT_DIR, os.path.join(DRIVE_DIR, OUT_DIR), dirs_exist_ok=True)
        for f in ("results_finetuned.csv", "experiments.csv"):
            shutil.copy2(f, os.path.join(DRIVE_DIR, f))
        print(f"\nModel və nəticələr Drive-a kopyalandı: {DRIVE_DIR}/{OUT_DIR}")
    else:
        print(f"\nDİQQƏT: Drive qoşulmayıb. Modeli əl ilə kopyalayın:\n  !cp -r {OUT_DIR} {DRIVE_DIR}/{OUT_DIR}")
    print(f"Model: {OUT_DIR}/ | nəticələr: results_finetuned.csv | təcrübə jurnalı: experiments.csv")


if __name__ == "__main__":
    main()
