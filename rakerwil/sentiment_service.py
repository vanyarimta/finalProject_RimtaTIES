# rakerwil/sentiment_service.py
"""
Sentiment Service (SVM-first → BERT ketika ragu)

- SVM jadi backend utama (cepat & ringan)
- Jika p_pos SVM masuk zona abu-abu, panggil IndoBERT sebagai second-opinion
- Hasil akhir: label (POS/AMB/NEG), p_pos final, Predict % (konsistensi), badge
- Bisa dipakai via class SentimentService atau fungsi adapter predict_sentiment(row)

Dependensi internal:
  - rakerwil/ml_svm.py         : SvmLabeler
  - rakerwil/sentiment.py      : BertLabeler (wrapper IndoBERT)
  - rakerwil/consistency.py    : consistency_pct, badge_from_pct (opsional; bila tidak ada, kolom predict% tak diisi)

Konfigurasi:
  - POS_THR / NEG_THR (default 0.60 / 0.40)
  - SVM_POS_STRONG / SVM_NEG_STRONG (default 0.75 / 0.25)
  - SVM_MODEL_PATH (default: BASE_DIR/svm_sentiment.pkl)
  - SENTIMENT_MODEL_ID (default: indobenchmark/indobert-base-p1)
Bisa di-set via Django settings atau environment variables.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional

import os

try:
    from django.conf import settings  # type: ignore
    BASE_DIR = settings.BASE_DIR
except Exception:
    BASE_DIR = os.getcwd()

# --- Ambang & model (baca dari settings/env) ---
def _getf(name: str, default: float) -> float:
    try:
        from django.conf import settings  # type: ignore
        val = getattr(settings, name, os.getenv(name, default))
    except Exception:
        val = os.getenv(name, default)
    return float(val)

def _gets(name: str, default: str) -> str:
    try:
        from django.conf import settings  # type: ignore
        val = getattr(settings, name, os.getenv(name, default))
    except Exception:
        val = os.getenv(name, default)
    return str(val)

POS_THR = _getf("POS_THR", 0.60)
NEG_THR = _getf("NEG_THR", 0.40)
SVM_POS_STRONG = _getf("SVM_POS_STRONG", 0.75)
SVM_NEG_STRONG = _getf("SVM_NEG_STRONG", 0.25)
SVM_MODEL_PATH = _gets("SVM_MODEL_PATH", os.path.join(BASE_DIR, "svm_sentiment.pkl"))
INDOBERT_MODEL_ID = _gets("SENTIMENT_MODEL_ID", "indobenchmark/indobert-base-p1")

# Konsistensi (opsional)
_HAS_CONSIST = True
try:
    from .consistency import consistency_pct, badge_from_pct
except Exception:
    _HAS_CONSIST = False

# Backend wrapper
_SVM_OK = True
_BERT_OK = True
try:
    from .ml_svm import SvmLabeler
except Exception as e:
    print("[sentiment_service] import SvmLabeler error:", e)
    _SVM_OK = False
try:
    from .sentiment import BertLabeler  # file kamu: rakerwil/sentiment.py
except Exception as e:
    print("[sentiment_service] import BertLabeler error:", e)
    _BERT_OK = False


@dataclass
class SentimentResult:
    source: str               # "SVM_STRONG" / "CASCADE(SVM→BERT)" / fallback
    label: str                # POS/AMB/NEG
    p_pos: float              # probabilitas final
    predict_pct: Optional[int]        # 0..100 (bisa None jika modul consistency tidak ada)
    predict_badge: Optional[str]      # "Sesuai"/"Meragukan"/"Tidak Sesuai" (bisa None)
    svm: Optional[Dict[str, Any]]     # jejak SVM (p_pos, label, raw)
    bert: Optional[Dict[str, Any]]    # jejak BERT (p_pos, label, p_raw)
    thresholds: Dict[str, Any]        # info ambang final & zona kuat SVM


class SentimentService:
    """
    Orchestrator: SVM → (jika ragu) BERT.
    """

    def __init__(
        self,
        *,
        svm_model_path: str = SVM_MODEL_PATH,
        bert_model_id: str = INDOBERT_MODEL_ID,
        pos_thr: float = POS_THR,
        neg_thr: float = NEG_THR,
        svm_pos_strong: float = SVM_POS_STRONG,
        svm_neg_strong: float = SVM_NEG_STRONG,
    ) -> None:
        if not (0.0 < neg_thr < pos_thr < 1.0):
            raise ValueError("NEG_THR harus < POS_THR dan keduanya di (0,1).")
        if not (0.0 < svm_neg_strong < svm_pos_strong < 1.0):
            raise ValueError("SVM_NEG_STRONG harus < SVM_POS_STRONG dan keduanya di (0,1).")

        self.pos_thr = float(pos_thr)
        self.neg_thr = float(neg_thr)
        self.svm_pos_strong = float(svm_pos_strong)
        self.svm_neg_strong = float(svm_neg_strong)

        # init backends
        self._svm = None
        self._bert = None

        if _SVM_OK:
            try:
                self._svm = SvmLabeler(path=svm_model_path, pos_thr=self.pos_thr, neg_thr=self.neg_thr)
            except Exception as e:
                print("[sentiment_service] SVM init error:", e)
                self._svm = None
                _SVM_OK_LOCAL = False
            else:
                _SVM_OK_LOCAL = True
        else:
            _SVM_OK_LOCAL = False

        if _BERT_OK:
            try:
                self._bert = BertLabeler(model_id=bert_model_id, pos_thr=self.pos_thr, neg_thr=self.neg_thr)
            except Exception as e:
                print("[sentiment_service] BERT init error:", e)
                self._bert = None
                _BERT_OK_LOCAL = False
            else:
                _BERT_OK_LOCAL = True
        else:
            _BERT_OK_LOCAL = False

        self._svm_ok = _SVM_OK_LOCAL
        self._bert_ok = _BERT_OK_LOCAL

    # ---------- public API ----------

    def predict(
        self,
        *,
        rating: Optional[int],                 # boleh None (kalau tidak ada rating, Predict% akan None)
        action: Optional[str],
        highlight: Optional[str],
        critique: Optional[str],
    ) -> SentimentResult:
        """
        Prediksi satu record dengan skema SVM-first cascade.
        """
        # 1) SVM dulu (jika ada)
        if self._svm_ok and self._svm is not None:
            s = self._svm.predict(action, highlight, critique)  # SvmOutput
            # Zona kuat → final
            if s.p_pos >= self.svm_pos_strong:
                final_p = float(s.p_pos)
                final_label = "POS"
                src = "SVM_STRONG"
                b_dict = None
            elif s.p_pos <= self.svm_neg_strong:
                final_p = float(s.p_pos)
                final_label = "NEG"
                src = "SVM_STRONG"
                b_dict = None
            else:
                # Zona ragu → BERT jika tersedia
                if self._bert_ok and self._bert is not None:
                    b = self._bert.predict(action, highlight, critique)  # BertOutput
                    agree = (b.label == s.label) or (b.label == "AMB") or (s.label == "AMB")
                    if agree:
                        w = 0.65  # SVM tetap dominan
                    else:
                        # makin dekat 0.5, bobot SVM turun sedikit
                        d = 1.0 - abs(s.p_pos - 0.5) * 2.0  # 0..1
                        w = max(0.45, min(0.75, 0.75 - 0.25 * d))
                    final_p = w * s.p_pos + (1 - w) * b.p_pos
                    final_label = self._label_from_prob(final_p)
                    src = "CASCADE(SVM→BERT)"
                    b_dict = {"p_pos": round(b.p_pos, 4), "label": b.label, "p_raw": b.p_raw}
                else:
                    # BERT tidak ada → pakai SVM saja
                    final_p = float(s.p_pos)
                    final_label = self._label_from_prob(final_p)
                    src = "SVM_ONLY"
                    b_dict = None

            svm_dict = {"p_pos": round(s.p_pos, 4), "label": s.label, "raw": s.raw}

        else:
            # SVM tidak tersedia → coba BERT
            if self._bert_ok and self._bert is not None:
                b = self._bert.predict(action, highlight, critique)
                final_p = float(b.p_pos)
                final_label = self._label_from_prob(final_p)
                src = "BERT_ONLY"
                b_dict = {"p_pos": round(b.p_pos, 4), "label": b.label, "p_raw": b.p_raw}
                svm_dict = None
            else:
                # fallback terakhir (seharusnya tidak terjadi kalau setup benar)
                final_p = 0.5
                final_label = "AMB"
                src = "NO_BACKEND"
                b_dict = None
                svm_dict = None

        # 2) Konsistensi (jika tersedia & rating ada)
        if _HAS_CONSIST and rating is not None:
            try:
                pct = int(consistency_pct(rating=int(rating), label=final_label, p_pos=float(final_p)))
                badge = badge_from_pct(pct)
            except Exception:
                pct, badge = None, None
        else:
            pct, badge = None, None

        return SentimentResult(
            source=src,
            label=final_label,
            p_pos=round(float(final_p), 4),
            predict_pct=pct,
            predict_badge=badge if badge is None else str(badge),
            svm=svm_dict,
            bert=b_dict,
            thresholds={
                "final": {"pos": self.pos_thr, "neg": self.neg_thr},
                "svm_strong": {"pos": self.svm_pos_strong, "neg": self.svm_neg_strong},
            },
        )

    # ---------- helpers ----------

    def _label_from_prob(self, p_pos: float) -> str:
        if p_pos >= self.pos_thr:
            return "POS"
        if p_pos <= self.neg_thr:
            return "NEG"
        return "AMB"


# ---------- Adapter fungsional (opsional) ----------
# Kalau `views.py` kamu lebih nyaman memanggil fungsi:
_service_singleton: Optional[SentimentService] = None

def _svc() -> SentimentService:
    global _service_singleton
    if _service_singleton is None:
        _service_singleton = SentimentService()
    return _service_singleton

def predict_sentiment(row: Any) -> Dict[str, Any]:
    """
    Adapter pemanggilan fungsional.
    - row bisa object (punya .rating/.one_word/.memorable_moment/.negative_feedback) atau dict.
    - Return dict siap dipakai di views untuk mengisi kolom tabel.

    Contoh:
        res = predict_sentiment(row)
        row.sentiment     = res["label"]
        row.prob_pos      = res["p_pos"]
        row.predict_pct   = res["predict_pct"]
        row.predict_badge = res["predict_badge"]
    """
    # ambil field dari object atau dict
    def _get(k: str) -> Optional[str]:
        if isinstance(row, dict):
            return row.get(k)
        return getattr(row, k, None)

    rating = _get("overall_rating") or _get("rating")
    action = _get("one_word")
    highlight = _get("memorable_moment")
    critique = _get("negative_feedback")

    res = _svc().predict(
        rating=int(rating) if rating not in (None, "", "None") else None,
        action=action, highlight=highlight, critique=critique
    )

    return {
        "source": res.source,
        "label": res.label,
        "p_pos": res.p_pos,
        "predict_pct": res.predict_pct,
        "predict_badge": res.predict_badge,
        "svm": res.svm,
        "bert": res.bert,
        "thresholds": res.thresholds,
    }
