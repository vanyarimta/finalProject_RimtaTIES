# rakerwil/consistency.py
"""
Konsistensi Rating <-> Teks (Predict %)

- Memetakan rating 1..10 ke skala [-1..+1]
- Memetakan sentimen teks (label, p_pos) ke skala [-1..+1]
- Menghitung kemiripan (similarity) 0..1, lalu dikali 100 → Predict %
- Opsional: penyesuaian kecil berbasis "hints" kata (positif/negatif)

Pemakaian:
    pct = consistency_pct(rating=9, label="POS", p_pos=0.72)
    badge = badge_from_pct(pct)  # "Sesuai" / "Meragukan" / "Tidak Sesuai"
"""

from __future__ import annotations
from typing import Iterable, Optional, Sequence, Tuple


# ---------------------- mapping helpers ----------------------

def rating_to_scale(v: int) -> float:
    """
    Map rating 1..10 -> [-1..+1] secara linear, center di 5.5
    """
    try:
        v_int = int(v)
    except Exception:
        v_int = 0
    x = (v_int - 5.5) / 4.5
    if x < -1.0: x = -1.0
    if x >  1.0: x =  1.0
    return float(x)


def text_to_scale(label: str, p_pos: float) -> float:
    """
    Map (label, p_pos) -> [-1..+1]
      - POS  : 0..+1 (semakin yakin → makin mendekati +1)
      - NEG  : -1..0 (semakin yakin → makin mendekati -1)
      - AMB  : 0.0
    """
    p = float(p_pos)
    lab = (label or "").upper()
    if lab == "POS":
        # normalisasi dari 0.5..1.0 → 0..1
        return max(0.0, (p - 0.5) / 0.5)
    if lab == "NEG":
        # normalisasi dari 0.5..1.0 atas (1-p) → 0..1, lalu beri tanda negatif
        return -max(0.0, ((1.0 - p) - 0.5) / 0.5)
    return 0.0  # AMB atau label tak dikenali


# ---------------------- optional hints ----------------------

def apply_hints_adjustment(s_text: float,
                           positive_hits: int = 0,
                           negative_hits: int = 0,
                           step: float = 0.15,
                           clamp: bool = True) -> float:
    """
    Penyesuaian kecil berdasarkan jumlah "hint" kata (+/-).
    Contoh: kalau ada kata positif dominan, dorong s_text sedikit ke arah +;
            kalau kata negatif dominan, dorong ke arah -.
    - step default 0.15; atur sesuai kebutuhan.
    """
    adj = float(s_text) + (positive_hits * step) - (negative_hits * step)
    if clamp:
        if adj < -1.0: adj = -1.0
        if adj >  1.0: adj =  1.0
    return float(adj)


# ---------------------- similarity & badges ----------------------

def similarity(rate_scale: float, text_scale: float) -> float:
    """
    Kemiripan 0..1 berbasis jarak absolut pada skala [-1..+1]
      sim = 1 - |rate - text| / 2
    """
    d = abs(float(rate_scale) - float(text_scale))
    sim = 1.0 - (d / 2.0)
    if sim < 0.0: sim = 0.0
    if sim > 1.0: sim = 1.0
    return float(sim)


def consistency_pct(rating: int,
                    label: str,
                    p_pos: float,
                    *,
                    positive_hits: int = 0,
                    negative_hits: int = 0,
                    use_hints: bool = True,
                    hint_step: float = 0.15) -> int:
    """
    Hitung Predict %:
      1) rating -> [-1..+1]
      2) (label, p_pos) -> [-1..+1]
      3) (opsional) adjust s_text dengan hints
      4) similarity -> 0..1
      5) *100, dibulatkan ke int
    """
    s_rate = rating_to_scale(rating)
    s_text = text_to_scale(label, p_pos)

    if use_hints and (positive_hits or negative_hits):
        s_text = apply_hints_adjustment(s_text,
                                        positive_hits=positive_hits,
                                        negative_hits=negative_hits,
                                        step=hint_step,
                                        clamp=True)

    sim = similarity(s_rate, s_text)
    return int(round(sim * 100.0))


def badge_from_pct(pct: int) -> str:
    """
    Ambang badge default:
      >= 70 : "Sesuai"
      40–69 : "Meragukan"
      <  40 : "Tidak Sesuai"
    """
    if pct >= 70:
        return "Sesuai"
    if pct >= 40:
        return "Meragukan"
    return "Tidak Sesuai"


# ---------------------- batch util ----------------------

def batch_consistency(records: Sequence[Tuple[int, str, float]],
                      *,
                      pos_hits: Sequence[int] | None = None,
                      neg_hits: Sequence[int] | None = None,
                      use_hints: bool = True,
                      hint_step: float = 0.15) -> list[int]:
    """
    Batch hitung predict %.
    records: list of (rating, label, p_pos)
    pos_hits/neg_hits: list jumlah hints positif/negatif per record (opsional)
    """
    n = len(records)
    pos_hits = pos_hits or [0] * n
    neg_hits = neg_hits or [0] * n
    out: list[int] = []
    for (rating, label, p_pos), ph, nh in zip(records, pos_hits, neg_hits):
        out.append(consistency_pct(rating, label, p_pos,
                                   positive_hits=ph,
                                   negative_hits=nh,
                                   use_hints=use_hints,
                                   hint_step=hint_step))
    return out


# ---------------------- CLI smoke test ----------------------

if __name__ == "__main__":  # pragma: no cover
    samples = [
        (9, "POS", 0.82),
        (9, "NEG", 0.20),
        (6, "AMB", 0.50),
        (3, "NEG", 0.71),
        (8, "POS", 0.61),
    ]
    for r, l, p in samples:
        pct = consistency_pct(r, l, p)
        print(r, l, p, "->", pct, badge_from_pct(pct))
