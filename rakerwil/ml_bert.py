# rakerwil/ml_bert.py
"""
IndoBERT Sentiment Labeler (secondary) untuk proyek RAPIM/RAKERWIL.

- Memuat model Hugging Face (default: indobenchmark/indobert-base-p1)
- Menghasilkan probabilitas POS (p_pos) + label POS/AMB/NEG sesuai ambang
- Menyediakan single predict & batch predict
- Mendukung kalibrator opsional (contoh: sklearn LogisticRegression yang
  menerima input [[p_raw]] dan mengembalikan prob kalibrasi)

Pemakaian cepat:
    from rakerwil.ml_bert import BertLabeler
    lab = BertLabeler(model_id="indobenchmark/indobert-base-p1", pos_thr=0.60, neg_thr=0.40)
    out = lab.predict("aksi...", "highlight...", "kritik...")
    print(out.label, out.p_pos)

Catatan:
- Untuk inference cepat di CPU, pertimbangkan model "indobenchmark/indobert-lite-base-p2".
- Jika punya kalibrator (fit di dev set), berikan via argumen `calibrator`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("transformers diperlukan untuk memuat model IndoBERT.") from e


@dataclass(frozen=True)
class BertOutput:
    """Hasil prediksi satu record."""
    p_pos: float           # probabilitas kelas positif (0..1) — sudah terkalibrasi jika calibrator diberikan
    label: str             # "POS" | "AMB" | "NEG"
    p_raw: Optional[float] = None  # prob softmax mentah (sebelum kalibrasi)


class BertLabeler:
    """
    Pembungkus IndoBERT untuk sentimen.

    Parameters
    ----------
    model_id : str
        Model HF yang akan dipakai (contoh: "indobenchmark/indobert-base-p1").
    pos_thr : float
        Ambang probabilitas untuk melabeli POS (default 0.60).
    neg_thr : float
        Ambang probabilitas untuk melabeli NEG (default 0.40).
    max_len : int
        Panjang token maksimum (default 192).
    device : Optional[str]
        "cuda" / "cpu" / "mps"; jika None dipilih otomatis (cuda jika tersedia).
    calibrator : Optional[Any]
        Objek dengan method `predict_proba([[p_raw]]) -> [[p_neg, p_pos]]`. Jika None, pakai p_raw langsung.
    text_joiner : Optional[callable]
        Fungsi kustom untuk menggabungkan (action, highlight, critique) → text. Jika None, gunakan joiner bawaan.
    """

    def __init__(
        self,
        model_id: str = "indobenchmark/indobert-base-p1",
        pos_thr: float = 0.60,
        neg_thr: float = 0.40,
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
        self._join = text_joiner or self._default_join

        # pilih device
        if device is not None:
            self.device = device
        else:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():  # Apple Silicon
                self.device = "mps"
            else:
                self.device = "cpu"

        # load tokenizer & model
        self.tok = AutoTokenizer.from_pretrained(self.model_id)
        self.m = AutoModelForSequenceClassification.from_pretrained(self.model_id, num_labels=2)
        self.m.eval()
        self.m.to(self.device)

    # ---------- public API ----------

    def predict(
        self,
        action: Optional[str],
        highlight: Optional[str],
        critique: Optional[str],
    ) -> BertOutput:
        """
        Prediksi untuk satu baris teks (action, highlight, critique).
        """
        text = self._join(action, highlight, critique)
        p_raw = self._forward_softmax([text])
        p_pos = self._calibrate(p_raw[0])
        label = self._label_from_prob(p_pos)
        return BertOutput(p_pos=round(p_pos, 6), label=label, p_raw=round(p_raw[0], 6))

    def batch_predict(
        self,
        items: Iterable[Tuple[Optional[str], Optional[str], Optional[str]]],
    ) -> List[BertOutput]:
        """
        Prediksi batch: items = iterable of (action, highlight, critique)
        """
        texts = [self._join(a, h, c) for (a, h, c) in items]
        p_raw_list = self._forward_softmax(texts)
        outs: List[BertOutput] = []
        for p_raw in p_raw_list:
            p_pos = self._calibrate(p_raw)
            outs.append(BertOutput(p_pos=round(p_pos, 6), label=self._label_from_prob(p_pos), p_raw=round(p_raw, 6)))
        return outs

    # ---------- internal helpers ----------

    @staticmethod
    def _default_join(a: Optional[str], h: Optional[str], c: Optional[str]) -> str:
        a = (a or "").strip()
        h = (h or "").strip()
        c = (c or "").strip()
        # Tag kolom dipertahankan; membantu model menangkap konteks ringan antar field
        return f"Aksi: {a} [SEP] Highlight: {h} [SEP] Kritik: {c}"

    def _forward_softmax(self, texts: Sequence[str]) -> List[float]:
        """
        Jalankan model → ambil probabilitas POS via softmax(logits).
        Return list p_raw (sebelum kalibrasi).
        """
        enc = self.tok(
            list(texts),
            truncation=True,
            padding=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.m(**enc).logits  # [N, 2]
            probs = F.softmax(logits, dim=-1)[:, 1]  # prob kelas POS
        return probs.detach().cpu().tolist()

    def _calibrate(self, p_raw: float) -> float:
        """
        Jika ada calibrator (sklearn), gunakan untuk memetakan p_raw → p_pos terkalibrasi.
        Jika tidak ada, langsung kembalikan p_raw.
        """
        if self.calibrator is None:
            return float(p_raw)
        try:
            import numpy as np  # type: ignore
        except Exception:  # pragma: no cover
            # kalau numpy tidak ada, fallback pakai p_raw
            return float(p_raw)
        p = self.calibrator.predict_proba(np.array([[p_raw]], dtype=float))[:, 1][0]
        return float(p)

    def _label_from_prob(self, p_pos: float) -> str:
        if p_pos >= self.pos_thr:
            return "POS"
        if p_pos <= self.neg_thr:
            return "NEG"
        return "AMB"


# ---------- opsional: CLI smoke test ----------
if __name__ == "__main__":  # pragma: no cover
    import argparse
    parser = argparse.ArgumentParser(description="IndoBERT Sentiment quick test")
    parser.add_argument("--model_id", default="indobenchmark/indobert-base-p1")
    parser.add_argument("--pos_thr", type=float, default=0.60)
    parser.add_argument("--neg_thr", type=float, default=0.40)
    parser.add_argument("--max_len", type=int, default=192)
    parser.add_argument("--aksi", default="akan koordinasi target tim")
    parser.add_argument("--highlight", default="materi jelas dan komprehensif")
    parser.add_argument("--kritik", default="ac kurang dingin di ruangan")
    args = parser.parse_args()

    lab = BertLabeler(
        model_id=args.model_id,
        pos_thr=args.pos_thr,
        neg_thr=args.neg_thr,
        max_len=args.max_len,
    )
    out = lab.predict(args.aksi, args.highlight, args.kritik)
    print({"label": out.label, "p_pos": out.p_pos, "p_raw": out.p_raw})
