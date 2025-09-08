# rakerwil/sentiment.py
"""
IndoBERT Sentiment Labeler (secondary) + Fallback keyword (offline-safe)

- Kelas BertLabeler:
    * Memuat model HF (default: indobenchmark/indobert-base-p1)
    * Menghasilkan p_pos (prob POS) + label POS/AMB/NEG sesuai ambang
    * Menyediakan predict() & batch_predict()
    * Opsi kalibrator (sklearn-like) bila tersedia

- Fallback:
    * Jika transformers/HF tidak tersedia atau load gagal,
      otomatis pakai model keyword sederhana (deterministik, offline-safe)

- Kompatibilitas:
    * `predict_many(texts)` disediakan agar kode lama tetap jalan
      (mengembalikan list (label, p_pos) untuk array teks tunggal).
"""

from __future__ import annotations
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

# Ambang default (bisa di-override via Django settings/env)
try:
    from django.conf import settings
    POS_THR = float(getattr(settings, "POS_THR", os.getenv("POS_THR", 0.60)))
    NEG_THR = float(getattr(settings, "NEG_THR", os.getenv("NEG_THR", 0.40)))
    MODEL_ID_DEFAULT = getattr(
        settings, "SENTIMENT_MODEL_ID", os.getenv("SENTIMENT_MODEL_ID", "indobenchmark/indobert-base-p1")
    )
except Exception:  # jika dipakai tanpa Django context
    POS_THR = float(os.getenv("POS_THR", 0.60))
    NEG_THR = float(os.getenv("NEG_THR", 0.40))
    MODEL_ID_DEFAULT = os.getenv("SENTIMENT_MODEL_ID", "indobenchmark/indobert-base-p1")


# ------------------------- Fallback (keyword) -------------------------

NEG_PATTERNS = [
    r"\b(tidak|nggak|ga|gak|kurang|buruk|jelek|mengecewakan|ribet|macet|telat|keluhan|komplain|sulit)\b",
    r"\b(tidak puas|kurang puas|tidak jelas|tidak nyaman|kecewa|kurang baik)\b",
]
POS_PATTERNS = [
    r"\b(bagus|mantap|keren|baik|puas|memuaskan|jelas|rapi|lancar|cepat|mantul|terbaik|nyaman|suka|mudah)\b",
]

def _simple_prob_pos(text: str) -> float:
    """
    Probabilitas POS sederhana & deterministik untuk fallback.
    """
    if not text or not text.strip():
        return 0.5
    t = text.lower()
    neg = any(re.search(p, t) for p in NEG_PATTERNS)
    pos = any(re.search(p, t) for p in POS_PATTERNS)
    if neg and not pos:
        return 0.15
    if pos and not neg:
        return 0.85
    if pos and neg:
        return 0.50
    return 0.55


# ------------------------- Dataclass Output -------------------------

@dataclass(frozen=True)
class BertOutput:
    p_pos: float            # probabilitas kelas positif (0..1) — pasca kalibrasi bila ada
    label: str              # "POS" | "AMB" | "NEG"
    p_raw: Optional[float] = None  # probabilitas softmax mentah (sebelum kalibrasi)


# ------------------------- Helper join -------------------------

def _join_text(a: Optional[str], h: Optional[str], c: Optional[str]) -> str:
    a = (a or "").strip()
    h = (h or "").strip()
    c = (c or "").strip()
    # tag kolom dipertahankan, membantu model membedakan konteks ringkas
    return f"Aksi: {a} [SEP] Highlight: {h} [SEP] Kritik: {c}"


# ------------------------- Kelas Wrapper IndoBERT -------------------------

class BertLabeler:
    """
    Pembungkus model HF untuk klasifikasi sentimen biner (POS vs NONPOS) dengan ambang POS/AMB/NEG.

    Parameters
    ----------
    model_id : str
        ID model HF (default dari settings/env). Contoh:
        - "indobenchmark/indobert-base-p1" (2-label)
        - "indobenchmark/indobert-lite-base-p2"
        - "w11wo/indonesian-roberta-base-sentiment-classifier" (3-label: NEG/NEU/POS)
    pos_thr : float
        Ambang probabilitas untuk melabeli POS (default 0.60).
    neg_thr : float
        Ambang probabilitas untuk melabeli NEG (default 0.40).
    max_len : int
        Panjang maksimum token (default 192).
    device : Optional[str]
        "cuda" / "cpu" / "mps"; jika None dipilih otomatis.
    calibrator : Optional[Any]
        Objek dengan method `predict_proba([[p_raw]]) -> [[p_neg, p_pos]]`.
        Jika None, p_raw dipakai apa adanya.
    text_joiner : Optional[callable]
        Fungsi gabung (action, highlight, critique) -> text. Default _join_text.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID_DEFAULT,
        pos_thr: float = POS_THR,
        neg_thr: float = NEG_THR,
        max_len: int = 192,
        device: Optional[str] = None,
        calibrator: Optional[Any] = None,
        text_joiner: Optional[Any] = None,
    ) -> None:
        if not (0.0 < neg_thr < pos_thr < 1.0):
            raise ValueError("neg_thr harus < pos_thr dan keduanya di (0,1).")
        self.model_id = model_id
        self.pos_thr = float(pos_thr)
        self.neg_thr = float(neg_thr)
        self.max_len = int(max_len)
        self.calibrator = calibrator
        self._join = text_joiner or _join_text

        # coba siapkan HF; kalau gagal → fallback keyword
        self._hf_ready = False
        self._tok = None
        self._mdl = None
        self._label_map = None  # id2label bila tersedia
        self._device = device or _autodevice()

        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore
            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id)
            self._mdl.eval()
            self._mdl.to(self._device)
            # siapkan id2label jika ada (untuk model 3-label)
            self._label_map = getattr(self._mdl.config, "id2label", None)
            self._hf_ready = True
        except Exception as e:
            # Tidak fatal: tetap bisa jalan dengan fallback keyword
            print("[sentiment] HF init failed; using fallback. Error:", e)
            self._hf_ready = False

    # ---------- API ----------

    def predict(
        self,
        action: Optional[str],
        highlight: Optional[str],
        critique: Optional[str],
    ) -> BertOutput:
        """
        Prediksi satu record.
        """
        text = self._join(action, highlight, critique)

        if self._hf_ready:
            p_raw = _hf_softmax_pos(self._tok, self._mdl, text, self.max_len, self._device, self._label_map)
            p_pos = _calibrate_if_needed(p_raw, self.calibrator)
            return BertOutput(p_pos=round(p_pos, 6), label=_label_from_prob(p_pos, self.pos_thr, self.neg_thr), p_raw=round(p_raw, 6))

        # Fallback keyword
        p_raw = _simple_prob_pos(text)
        p_pos = _calibrate_if_needed(p_raw, self.calibrator)
        return BertOutput(p_pos=round(p_pos, 6), label=_label_from_prob(p_pos, self.pos_thr, self.neg_thr), p_raw=round(p_raw, 6))

    def batch_predict(
        self,
        items: Iterable[Tuple[Optional[str], Optional[str], Optional[str]]],
    ) -> List[BertOutput]:
        """
        Prediksi batch: items = iterable of (action, highlight, critique)
        """
        texts = [self._join(a, h, c) for (a, h, c) in items]

        if self._hf_ready:
            p_raw_list = _hf_softmax_pos_many(self._tok, self._mdl, texts, self.max_len, self._device, self._label_map)
            outs: List[BertOutput] = []
            for p_raw in p_raw_list:
                p_pos = _calibrate_if_needed(p_raw, self.calibrator)
                outs.append(BertOutput(p_pos=round(p_pos, 6), label=_label_from_prob(p_pos, self.pos_thr, self.neg_thr), p_raw=round(p_raw, 6)))
            return outs

        # Fallback keyword
        outs: List[BertOutput] = []
        for t in texts:
            p_raw = _simple_prob_pos(t)
            p_pos = _calibrate_if_needed(p_raw, self.calibrator)
            outs.append(BertOutput(p_pos=round(p_pos, 6), label=_label_from_prob(p_pos, self.pos_thr, self.neg_thr), p_raw=round(p_raw, 6)))
        return outs


# ------------------------- Helper HF & Kalibrasi -------------------------

def _autodevice() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        # Apple Silicon MPS
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"

def _label_from_prob(p_pos: float, pos_thr: float, neg_thr: float) -> str:
    if p_pos >= pos_thr:
        return "POS"
    if p_pos <= neg_thr:
        return "NEG"
    return "AMB"

def _calibrate_if_needed(p_raw: float, calibrator: Optional[Any]) -> float:
    if calibrator is None:
        return float(p_raw)
    try:
        import numpy as np  # type: ignore
    except Exception:
        return float(p_raw)
    p = calibrator.predict_proba(np.array([[float(p_raw)]], dtype=float))[:, 1][0]
    return float(p)

def _hf_softmax_pos(tokenizer, model, text: str, max_len: int, device: str, id2label: Optional[dict]) -> float:
    """
    Hitung p_pos dari HF model.
    - Jika 2-label: ambil softmax[:,1]
    - Jika 3-label (NEG/NEU/POS): ambil skor label yang mengandung 'POS'
    """
    import torch
    import torch.nn.functional as F
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits  # [1, C]
        probs = F.softmax(logits, dim=-1)[0]  # [C]
    c = probs.shape[0]
    if c == 2:
        return float(probs[1].item())
    # c>2 → cari label POS
    if id2label:
        for i in range(c):
            if "POS" in str(id2label.get(i, "")).upper():
                return float(probs[i].item())
    # fallback: ambil argmax; jika bukan POS, pakai heuristik
    i_max = int(torch.argmax(probs).item())
    if id2label and "POS" in str(id2label.get(i_max, "")).upper():
        return float(probs[i_max].item())
    # jika tidak jelas, gunakan 0.5 agar netral
    return 0.5

def _hf_softmax_pos_many(tokenizer, model, texts: Sequence[str], max_len: int, device: str, id2label: Optional[dict]) -> List[float]:
    import torch
    import torch.nn.functional as F
    if not texts:
        return []
    enc = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits  # [N, C]
        probs = F.softmax(logits, dim=-1)  # [N, C]
    n, c = probs.shape
    out: List[float] = []
    if c == 2:
        out = probs[:, 1].detach().cpu().tolist()
        return [float(x) for x in out]
    # c>2: cari indeks POS
    pos_idx = None
    if id2label:
        for i in range(c):
            if "POS" in str(id2label.get(i, "")).upper():
                pos_idx = i
                break
    if pos_idx is not None:
        out = probs[:, pos_idx].detach().cpu().tolist()
        return [float(x) for x in out]
    # fallback: tidak jelas → kembalikan 0.5
    return [0.5 for _ in range(n)]


# ------------------------- Kompatibilitas API lama -------------------------

@lru_cache(maxsize=1)
def _lazy_labeler() -> BertLabeler:
    """
    Buat instance BertLabeler sekali (lazy).
    """
    try:
        return BertLabeler(model_id=MODEL_ID_DEFAULT, pos_thr=POS_THR, neg_thr=NEG_THR)
    except Exception as e:
        # Jika gagal total (mestinya jarang), kembalikan labeler dummy dengan fallback
        print("[sentiment] BertLabeler init failed; falling back to keyword-only. Error:", e)
        # dummy labeler yang memaksa _hf_ready=False
        bl = BertLabeler.__new__(BertLabeler)  # bypass __init__
        bl.model_id = MODEL_ID_DEFAULT
        bl.pos_thr = POS_THR
        bl.neg_thr = NEG_THR
        bl.max_len = 192
        bl.calibrator = None
        bl._join = _join_text
        bl._hf_ready = False
        bl._tok = None
        bl._mdl = None
        bl._label_map = None
        bl._device = "cpu"
        return bl  # type: ignore[return-value]

def predict_many(texts: Iterable[str]) -> List[Tuple[str, float]]:
    """
    API lama: kembalikan list (label, p_pos) untuk sederet teks (tanpa 3 kolom).
    - Untuk kompatibilitas dengan kode existing yang memanggil sentimen.py lama.
    - Gunakan hanya jika teks tunggal (review/feedback gabungan).
    """
    texts = [t if (t is not None) else "" for t in texts]
    lab = _lazy_labeler()
    out: List[Tuple[str, float]] = []
    # gunakan path "gabungan teks tunggal" → masukkan ke kolom aksi agar tetap terisi
    for t in texts:
        o = lab.predict(action=t, highlight="", critique="")
        out.append((o.label if o.label != "AMB" else ("POS" if o.p_pos >= 0.5 else "NEG"), float(o.p_pos)))
    return out
