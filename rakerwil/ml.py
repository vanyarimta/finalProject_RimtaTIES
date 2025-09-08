# rakerwil/ml.py
import re
from collections import Counter

# ====== cache IndoBERT (jika tersedia) ======
_MODEL = None
_TOKENIZER = None
_HAS_TORCH = False
_MODEL_VERSION = "indobert_v2"

# ====== kamus/aturan untuk fallback ======
# Frasa negatif jelas
_NEG_PATTERNS = [
    r"\b(tidak|tak|gak|ga|gk|nggak)\b.*\b(bagus|puas|nyaman|sesuai|baik|cepat)\b",
    r"\b(kurang)\b.*\b(baik|bagus|nyaman|cepat|bersih)\b",
    r"\b(jelek|buruk|parah|mengecewakan|mengecewa|kecewa|kapok)\b",
    r"\b(mac(et)?|antri|antre|telat|terlambat|lambat|lemot|lelet|berantakan|kacau|ribet|susah)\b",
    r"\b(mahal|overprice|tipu|bohong)\b",
    r"\b(bising|panas|bau|kotor)\b",
    r"\b(komplain|keluhan|protes)\b",
    # nada “minta diperbaiki” -> negatif ringan
    r"\b(semoga|harap|mohon)\b.*\b(lebih baik|diperbaiki|perbaikan)\b",
]
_NEG_RE = [re.compile(p, re.I) for p in _NEG_PATTERNS]

_POS_WORDS = set("""
bagus baik mantap keren memuaskan puas cepat responsif ramah murah bersih nyaman
top oke mantul recommended terbaik helpful terima kasih mantapp mantappu jiwa
""".split())

_NEG_WORDS = set("""
buruk jelek kecewa mengecewakan sedih marah lambat lemot lelet ribet susah mahal
bising panas bau kotor macet antri antre telat terlambat parah bohong tipu kacau berantakan
""".split())

_INTENS = set("banget bangettt sekali amat parah bgt".split())
_NEGATORS = set("tidak tak gak gk ga nggak enggak bukan kurang".split())

_STOP = set("""
yang dan di ke dari untuk pada dengan ini itu atau tapi namun karena jadi agar dalam supaya sudah
belum masih akan telah sangat lebih kurang ada adalah ialah yaitu pun nya lah kok kan deh dong sih tuh nih
""".split())

_EMO_MAP = {"😡":" marah ","😠":" marah ","😞":" kecewa ","😢":" sedih ","😭":" sedih ",
            "😫":" capek ","👍":" bagus ","❤️":" suka "}

_SLANG_MAP = {
    "ga":"tidak","gak":"tidak","gk":"tidak","nggak":"tidak","enggak":"tidak",
    "bgt":"banget","bngt":"banget","krn":"karena","tp":"tapi","sm":"sama",
    "ok":"oke","tq":"terima kasih","makasih":"terima kasih","thanks":"terima kasih",
}

# ====== util ======
def normalize(text: str) -> str:
    if not text:
        return ""
    t = text
    for k, v in _EMO_MAP.items():
        t = t.replace(k, v)
    t = t.lower()
    t = re.sub(r"(.)\1{2,}", r"\1", t)  # baaagus -> bagus
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    toks = []
    for w in t.split():
        toks.append(_SLANG_MAP.get(w, w))
    t = " ".join(toks)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def top_words(text: str, k: int = 50):
    t = normalize(text)
    cnt = Counter(w for w in t.split() if w not in _STOP and len(w) > 2)
    return cnt.most_common(k)

# ====== IndoBERT lazy load ======
def _lazy_load():
    global _MODEL, _TOKENIZER, _HAS_TORCH
    if _MODEL is not None:
        return
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore
        _TOKENIZER = AutoTokenizer.from_pretrained("ayameRushia/indobert-sentiment-classification")
        _MODEL = AutoModelForSequenceClassification.from_pretrained("ayameRushia/indobert-sentiment-classification")
        _HAS_TORCH = True
    except Exception as e:
        _MODEL = "fallback"
        _TOKENIZER = None
        _HAS_TORCH = False
        print(f"[WARN] transformers/torch tidak tersedia; pakai fallback. err={e}")

# ====== skoring lexical yang lebih tegas ======
def _lexical_score(toks):
    pos = neg = 0
    n = len(toks)
    for i, w in enumerate(toks):
        if w in _POS_WORDS: pos += 1
        if w in _NEG_WORDS: neg += 1
        # pola negator + positif di jendela dekat -> negatif
        if w in _NEGATORS:
            for j in range(i+1, min(i+4, n)):
                if toks[j] in _POS_WORDS:
                    neg += 1
        # intensifier menaikkan bobot token sebelumnya
        if w in _INTENS and i > 0:
            if toks[i-1] in _POS_WORDS: pos += 1
            if toks[i-1] in _NEG_WORDS: neg += 1
    # pattern frase
    t_join = " ".join(toks)
    if any(rx.search(t_join) for rx in _NEG_RE):
        neg += 2

    # konversi hits ke probabilitas
    if pos == 0 and neg == 0:
        return 0.50
    if neg >= pos + 2:
        return 0.22  # negatif kuat
    if neg > pos:
        return 0.35  # negatif ringan
    if pos >= neg + 2:
        return 0.78  # positif kuat
    return 0.65       # positif ringan

# ====== API utama ======
def predict(text: str, rating: float | None = None):
    """
    return (label, prob_pos, keywords, model_version)
    - label: 'POS' atau 'NEG'
    - prob_pos: 0..1
    - rating: opsional, hanya dipakai utk kalibrasi ringan saat probabilitas ambigu
    """
    raw = (text or "").strip()
    if not raw:
        # tanpa teks -> netral cond. gunakan rating kalau ada
        base = 0.50
        if rating is not None:
            base = max(0.0, min(1.0, 0.50 + 0.20*((rating-5.0)/5.0)))
        label = "POS" if base >= 0.5 else "NEG"
        return (label, base, [], _MODEL_VERSION)

    _lazy_load()
    norm = normalize(raw)

    # 1) IndoBERT kalau ada
    if _HAS_TORCH and _MODEL != "fallback":
        import torch  # type: ignore
        from torch.nn import functional as F  # type: ignore
        inputs = _TOKENIZER(norm, truncation=True, padding=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            logits = _MODEL(**inputs).logits.squeeze(0)
            probs = F.softmax(logits, dim=-1).cpu().numpy().tolist()
        prob_neg, prob_pos = float(probs[0]), float(probs[1])
        base = prob_pos

    else:
        # 2) Fallback lexical yang tajam
        toks = [w for w in norm.split() if w not in _STOP]
        base = _lexical_score(toks)

    # 3) Kalibrasi ringan oleh rating (hanya saat ambigu)
    if rating is not None and abs(base - 0.5) <= 0.12:
        # geser max +-0.25 proporsional ke deviasi rating dari 5
        base = base + 0.25 * ((rating - 5.0) / 5.0)
        base = max(0.0, min(1.0, base))

    label = "POS" if base >= 0.5 else "NEG"

    # keywords sederhana (untuk popup Explorer)
    kw = [w for w, _ in top_words(raw, 5)]
    return (label, float(base), kw, _MODEL_VERSION + ("_bert" if _HAS_TORCH else "_fb"))
