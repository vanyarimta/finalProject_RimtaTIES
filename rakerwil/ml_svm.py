# rakerwil/ml_svm.py
"""
SVM Sentiment Labeler (utama) untuk proyek RAPIM/RAKERWIL.

- Memuat pipeline SVM ter-kalibrasi (disarankan: CalibratedClassifierCV(LinearSVC))
- Menghasilkan probabilitas POS (p_pos) + label POS/AMB/NEG sesuai ambang
- Menyediakan single predict & batch predict
- Aman jika model belum memiliki predict_proba (fallback sigmoid atas decision_function)

Catatan:
- Sebaiknya latih SVM dengan CalibratedClassifierCV agar predict_proba valid.
- Ambang default POS/NEG disamakan dengan backend lain (0.60 / 0.40) demi konsistensi UI.

Pemakaian cepat:
    from rakerwil.ml_svm import SvmLabeler
    svm = SvmLabeler(path="svm_sentiment.pkl", pos_thr=0.60, neg_thr=0.40)
    out = svm.predict("aksi...", "highlight...", "kritik...")
    print(out.label, out.p_pos)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple, Union, Any, Dict
import math
import warnings

try:
    import joblib  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("joblib diperlukan untuk memuat model SVM (.pkl).") from e


@dataclass(frozen=True)
class SvmOutput:
    """Hasil prediksi satu record."""
    p_pos: float          # probabilitas kelas positif (0..1)
    label: str            # "POS" | "AMB" | "NEG"
    raw: Optional[float] = None  # nilai mentah (proba atau decision score)


class SvmLabeler:
    """
    Pembungkus pipeline SVM untuk sentimen (utama).

    Parameters
    ----------
    path : str
        Lokasi file .pkl hasil training (Pipeline dengan TfidfVectorizer + CalibratedClassifierCV(LinearSVC)).
    pos_thr : float
        Ambang probabilitas untuk melabeli POS (default 0.60).
    neg_thr : float
        Ambang probabilitas untuk melabeli NEG (default 0.40).
    text_joiner : Optional[callable]
        Fungsi kustom untuk menggabungkan (action, highlight, critique) → text. Jika None, gunakan joiner bawaan.
    """

    def __init__(
        self,
        path: str = "svm_sentiment.pkl",
        pos_thr: float = 0.60,
        neg_thr: float = 0.40,
        text_joiner: Optional[Any] = None,
    ) -> None:
        if not (0.0 < neg_thr < pos_thr < 1.0):
            raise ValueError("neg_thr harus < pos_thr dan keduanya di (0,1).")

        self.path = path
        self.pos_thr = float(pos_thr)
        self.neg_thr = float(neg_thr)
        self._pipe = self._load_pipeline(path)
        self._join = text_joiner or self._default_join

        # cek kemampuan probabilitas
        self._has_proba = hasattr(self._pipe, "predict_proba")
        if not self._has_proba and not hasattr(self._pipe, "decision_function"):
            raise AttributeError(
                "Model tidak memiliki predict_proba atau decision_function. "
                "Latih dengan CalibratedClassifierCV(LinearSVC) agar tersedia predict_proba."
            )
        if not self._has_proba:
            warnings.warn(
                "Model SVM tidak memiliki predict_proba; fallback ke sigmoid(decision_function). "
                "Probabilitas mungkin tidak terkalibrasi.",
                RuntimeWarning,
                stacklevel=2,
            )

    # ---------- public API ----------

    def predict(
        self,
        action: Optional[str],
        highlight: Optional[str],
        critique: Optional[str],
    ) -> SvmOutput:
        """
        Prediksi untuk satu baris teks (action, highlight, critique).
        """
        text = self._join(action, highlight, critique)
        p_pos, raw = self._prob_pos([text])
        label = self._label_from_prob(p_pos)
        return SvmOutput(p_pos=round(p_pos, 6), label=label, raw=raw)

    def batch_predict(
        self,
        items: Iterable[Tuple[Optional[str], Optional[str], Optional[str]]],
    ) -> List[SvmOutput]:
        """
        Prediksi batch: items = iterable of (action, highlight, critique)
        """
        texts = [self._join(a, h, c) for (a, h, c) in items]
        p_list, raw_list = self._prob_pos(texts, return_all=True)
        out: List[SvmOutput] = []
        for p, raw in zip(p_list, raw_list):
            out.append(SvmOutput(p_pos=round(p, 6), label=self._label_from_prob(p), raw=raw))
        return out

    # ---------- internal helpers ----------

    @staticmethod
    def _load_pipeline(path: str) -> Any:
        try:
            pipe = joblib.load(path)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Gagal memuat model SVM di '{path}'. Pastikan file .pkl sudah dibuat."
            ) from e
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"Gagal memuat pipeline SVM dari '{path}': {e}") from e
        return pipe

    @staticmethod
    def _default_join(a: Optional[str], h: Optional[str], c: Optional[str]) -> str:
        a = (a or "").strip()
        h = (h or "").strip()
        c = (c or "").strip()
        # mempertahankan tag bidang agar vektorizer belajar konteks ringan antar kolom
        return f"Aksi: {a} [SEP] Highlight: {h} [SEP] Kritik: {c}"

    def _prob_pos(
        self,
        texts: Sequence[str],
        return_all: bool = False,
    ) -> Union[float, Tuple[List[float], List[Optional[float]]]]:
        """
        Hitung probabilitas POS untuk satu atau banyak text.

        Return
        ------
        jika return_all=False: float p_pos
        jika return_all=True: (list_p_pos, list_raw)
        """
        if self._has_proba:
            proba = self._pipe.predict_proba(texts)  # shape: [n, 2]
            p_list = [float(p[1]) for p in proba]
            raw_list: List[Optional[float]] = [None] * len(p_list)
        else:
            # fallback: pakai decision_function lalu sigmoid (Platt-like, tapi TIDAK terkalibrasi)
            scores = self._pipe.decision_function(texts)  # shape: [n]
            if not hasattr(scores, "__len__"):
                scores = [float(scores)]
            p_list = [self._sigmoid(float(s)) for s in scores]  # 1/(1+e^-s)
            raw_list = [float(s) for s in scores]

        if return_all:
            return p_list, raw_list
        return p_list[0]

    @staticmethod
    def _sigmoid(x: float) -> float:
        # hindari overflow
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        else:
            z = math.exp(x)
            return z / (1.0 + z)

    def _label_from_prob(self, p_pos: float) -> str:
        if p_pos >= self.pos_thr:
            return "POS"
        if p_pos <= self.neg_thr:
            return "NEG"
        return "AMB"


# ---------- opsional: CLI smoke test ----------
if __name__ == "__main__":  # pragma: no cover
    import argparse
    parser = argparse.ArgumentParser(description="SVM Sentiment quick test")
    parser.add_argument("--model", default="svm_sentiment.pkl", help="path ke .pkl")
    parser.add_argument("--pos_thr", type=float, default=0.60)
    parser.add_argument("--neg_thr", type=float, default=0.40)
    parser.add_argument("--aksi", default="akan koordinasi target tim")
    parser.add_argument("--highlight", default="materi jelas dan komprehensif")
    parser.add_argument("--kritik", default="ac kurang dingin di ruangan")
    args = parser.parse_args()

    svm = SvmLabeler(path=args.model, pos_thr=args.pos_thr, neg_thr=args.neg_thr)
    out = svm.predict(args.aksi, args.highlight, args.kritik)
    print({"label": out.label, "p_pos": out.p_pos, "raw": out.raw})
