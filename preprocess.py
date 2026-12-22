"""Preprocessing bersama untuk tahap offline dan online.
v1 = aturan UTS (ditulis ulang dari Tabel 4 laporan), v2 = perbaikan UAS."""
import re
from functools import lru_cache
from langdetect import detect, DetectorFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DetectorFactory.seed = 42
stemmer = StemmerFactory().create_stemmer()
stem = lru_cache(maxsize=None)(stemmer.stem)
NEG = {"tidak", "bukan", "belum", "kurang", "no", "not", "never"}
STOP = (set(StopWordRemoverFactory().get_stop_words()) | set(ENGLISH_STOP_WORDS)
        | {"nya", "sih", "deh", "dong", "aja", "nih", "yaa"}) - NEG
STOP_V2 = {"sangat", "sini", "jadi", "buat", "kalau", "lebih", "satu", "banyak", "tempat", "bagus", "bali"}
SLANG = dict(p.split(":") for p in (
    "yg:yang dgn:dengan gak:tidak ga:tidak gk:tidak nggak:tidak tdk:tidak bgt:banget "
    "htm:tiket krn:karena tp:tapi jg:juga bs:bisa sdh:sudah udh:sudah udah:sudah blm:belum "
    "dr:dari utk:untuk dlm:dalam sm:sama bw:bawa dgr:dengar kmrn:kemarin lg:lagi "
    "jgn:jangan sy:saya klo:kalau kalo:kalau").split())
SLANG_V2 = {"kesini": "sini", "ckup": "cukup", "gnti": "ganti", "inget": "ingat"}
KEEP = {"pemandangan", "kendaraan", "pemandu", "termasuk"}  # cegah overstemming (v2)
NAMES = {"besakih", "sekumpul", "tegenungan", "uluwatu", "tanah", "lot", "ubud",
         "kuta", "sanur", "ulun", "danu", "beratan", "karangasem", "ujung"}
MASK = [(r"https?://\S+|www\.\S+", "[URL]"), (r"\S+@\S+\.\w+", "[EMAIL]"),
        (r"(?<!\d)(\+62|62|0)8\d{7,11}", "[PHONE]"), (r"@\w+", "[USER]")]

def mask(text):
    for pattern, tag in MASK:
        text = re.sub(pattern, tag, text)
    return text

def preprocess(text, version="v2"):
    v2 = version == "v2"
    text = str(text)
    if "(Diterjemahkan oleh Google)" in text:
        text = text.split("(Diterjemahkan oleh Google)")[1].split("(Asli)")[0]
    text = mask(text)
    try:
        lang = detect(text)
    except Exception:
        lang = "id"
    text = re.sub(r"\[\w+\]", " ", text).lower().replace("n't", " not")
    if v2:  # harga dipertahankan sebagai penanda
        text = re.sub(r"(rp\.?\s*)?\d{1,3}([.,]\d{3})+|\b\d+\s?(rb|ribu|k)\b|\b\d{4,}\b",
                      " hargatiket ", text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    slang = {**SLANG, **SLANG_V2} if v2 else SLANG
    stop = STOP | STOP_V2 if v2 else STOP
    out = []
    # v2: negasi tidak boleh melintasi batas kalimat
    for sentence in (re.split(r"[.!?\n;]+", text) if v2 else [text]):
        words = [slang.get(w, w) for w in re.sub(r"[^a-z\s]", " ", sentence).split()]
        words = [w for w in words if len(w) >= 3 or w in NEG]
        i = 0
        while i < len(words):
            w, negation = words[i], ""
            if w in NEG:
                j = i + 1
                while j < len(words) and j <= i + 2 and words[j] in STOP:
                    j += 1
                if j >= len(words):
                    break
                negation, w, i = w + "_", words[j], j
            i += 1
            if not negation and w in stop:
                continue
            if lang != "en" and w not in NAMES and not (v2 and w in KEEP):
                w = stem(w)
            if w and (negation or w not in stop):
                out.append(negation + w)
    return " ".join(out)
