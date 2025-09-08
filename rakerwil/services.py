# rakerwil/services.py
import os, re, json
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import pandas as pd
from django.conf import settings

from .geo import PROVINCE_COORDS, ALIAS_TO_PROVINCE

# ====== Konfigurasi & path dasar ======
BASE_DIR = settings.BASE_DIR
EXCEL_FILE = os.path.join(BASE_DIR, "rakerwil", "data_rakerwil.xlsx")
SUBMISSION_STORE = os.path.join(BASE_DIR, "rakerwil", "submissions.json")
PRED_CSV = os.path.join(BASE_DIR, "rakerwil", "notebooks", "predictions.csv")
PRED_JSON = os.path.join(BASE_DIR, "rakerwil", "notebooks", "predictions.json")

# Ambang & model (bisa override via settings / .env)
POS_THR = float(getattr(settings, "POS_THR", os.getenv("POS_THR", 0.60)))
NEG_THR = float(getattr(settings, "NEG_THR", os.getenv("NEG_THR", 0.40)))
SVM_POS_STRONG = float(getattr(settings, "SVM_POS_STRONG", os.getenv("SVM_POS_STRONG", 0.75)))
SVM_NEG_STRONG = float(getattr(settings, "SVM_NEG_STRONG", os.getenv("SVM_NEG_STRONG", 0.25)))

SVM_MODEL_PATH = getattr(settings, "SVM_MODEL_PATH", os.getenv("SVM_MODEL_PATH", os.path.join(BASE_DIR, "svm_sentiment.pkl")))
INDOBERT_MODEL_ID = getattr(settings, "SENTIMENT_MODEL_ID", os.getenv("SENTIMENT_MODEL_ID", "indobenchmark/indobert-base-p1"))

# Konsistensi (opsional). Jika modul tidak ada, kolom Predict tidak diisi.
_HAS_CONSIST = True
try:
    from .consistency import consistency_pct, badge_from_pct
except Exception:
    _HAS_CONSIST = False


# ====== Util normalisasi & IO ======
def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("’", "'")
    return re.sub(r"[^a-z0-9 ]+", "", s)

def _read_excel(path: str) -> pd.DataFrame:
    import openpyxl  # ensure engine available
    return pd.read_excel(path, engine="openpyxl")

def _smart_map_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "id": "id", "nama": "name", "name": "name",
        "area": "area", "wilayah": "area",
        "date": "date", "tanggal": "date", "datetime": "date",
        "overall rating": "overall_rating", "rating": "overall_rating",
        "1 satu kata": "one_word", "one word": "one_word",
        "memorable moment": "memorable_moment",
        "kritik": "negative_feedback",
        "negative feedback": "negative_feedback",
        "review": "review_text", "feedback": "review_text",
    }
    colmap = {}
    for c in df.columns:
        key = _norm(str(c))
        if key in mapping:
            colmap[c] = mapping[key]
    out = df.rename(columns=colmap).copy()
    for needed in [
        "id", "name", "area", "date",
        "one_word", "memorable_moment", "negative_feedback",
        "overall_rating", "review_text"
    ]:
        if needed not in out.columns:
            out[needed] = None
    out["overall_rating"] = pd.to_numeric(out["overall_rating"], errors="coerce")
    # review_text fallback ke gabungan kolom
    mask = out["review_text"].isna() | (out["review_text"]=="")
    if mask.any():
        out.loc[mask, "review_text"] = (
            out["negative_feedback"].fillna("").astype(str).str.strip() + " " +
            out["memorable_moment"].fillna("").astype(str).str.strip() + " " +
            out["one_word"].fillna("").astype(str).str.strip()
        ).str.strip()
    try:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date.astype(str)
    except Exception:
        out["date"] = out["date"].astype(str)
    return out.where(pd.notna(out), None)

def load_excel_records() -> List[Dict]:
    if not os.path.exists(EXCEL_FILE):
        return []
    try:
        df = _read_excel(EXCEL_FILE)
        df = _smart_map_columns(df)
        use = df[[
            "id","name","area","date",
            "one_word","memorable_moment","negative_feedback",
            "overall_rating","review_text"
        ]].copy()
        return use.where(pd.notna(use), None).to_dict("records")
    except Exception as e:
        print("[services] Excel error:", e)
        return []

def load_submissions() -> List[Dict]:
    if not os.path.exists(SUBMISSION_STORE):
        return []
    try:
        with open(SUBMISSION_STORE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        print("[services] Submissions error:", e)
        return []

def merge_records() -> List[Dict]:
    base = load_excel_records()
    subs = load_submissions()
    for i, r in enumerate(subs, start=1):
        r.setdefault("id", f"S{i}")
        for k in ["name","area","date","one_word","memorable_moment",
                  "negative_feedback","overall_rating","review_text"]:
            r.setdefault(k, None)
    return base + subs

def _load_notebook_predictions() -> Optional[pd.DataFrame]:
    try:
        if os.path.exists(PRED_CSV):
            df = pd.read_csv(PRED_CSV)
        elif os.path.exists(PRED_JSON):
            df = pd.read_json(PRED_JSON)
        else:
            return None
        # Normalisasi nama kolom prediksi
        df = df.rename(columns={
            "probability": "prob_pos",
            "prob_pos_class": "prob_pos",
            "pred": "sentiment",
            "label": "sentiment",
            "text": "review_text"
        })
        for need in ["id","area","date","review_text","sentiment","prob_pos"]:
            if need not in df.columns:
                df[need] = None
        df["sentiment"] = df["sentiment"].fillna("").str.upper().map(lambda x: "POS" if x.startswith("P") else "NEG")
        df["prob_pos"] = pd.to_numeric(df["prob_pos"], errors="coerce")
        return df
    except Exception as e:
        print("[services] Notebook pred load error:", e)
        return None


# ====== Fallback IndoBERT sederhana (tetap dipertahankan) ======
class SafeIndoBert:
    """
    Coba pakai transformers pipeline jika tersedia offline.
    Kalau tidak, pakai heuristic sederhana (lexicon).
    """
    def __init__(self):
        self._pipe = None
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
            model_dir = getattr(settings, "INDOBERT_MODEL_DIR", None)
            if model_dir and os.path.isdir(model_dir):
                tok = AutoTokenizer.from_pretrained(model_dir)
                mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
                self._pipe = TextClassificationPipeline(model=mdl, tokenizer=tok, framework="pt", return_all_scores=True)
                # mapping label assumed: {LABEL_0: NEG, LABEL_1: POS} — sesuaikan bila beda
                self._label_pos = getattr(settings, "INDOBERT_POS_LABEL", "LABEL_1")
            else:
                self._pipe = None
        except Exception as e:
            print("[services] transformers not available:", e)
            self._pipe = None

        # leksikon minimal untuk fallback
        self.pos_words = {"mantap","bagus","hebat","baik","keren","puas","lancar","terbaik","suka","nyaman","mudah"}
        self.neg_words = {"jelek","buruk","kurang","macet","telat","lelet","ribet","tidak","mengecewakan","sulit","keluhan","komplain"}

    def predict_proba(self, texts: List[str]) -> List[Tuple[str,float]]:
        out = []
        if self._pipe is not None:
            try:
                preds = self._pipe(texts, truncation=True)
                # preds: list of list of dict(label, score)
                for scores in preds:
                    d = {s["label"]: s["score"] for s in scores}
                    p = float(d.get(getattr(self, "_label_pos", "LABEL_1"), 0.5))
                    label = "POS" if p >= 0.5 else "NEG"
                    out.append((label, p))
                return out
            except Exception as e:
                print("[services] IndoBERT pipeline error:", e)

        # fallback heuristic
        for t in texts:
            t = (t or "").lower()
            pos = sum(word in t for word in self.pos_words)
            neg = sum(word in t for word in self.neg_words)
            if pos == 0 and neg == 0:
                out.append(("POS", 0.55))  # netral → sedikit condong positif
            elif pos >= neg:
                out.append(("POS", min(0.9, 0.6 + 0.05*pos)))
            else:
                ppos = max(0.05, 0.5 - 0.07*neg)  # convert to prob_pos
                out.append(("POS" if ppos>=0.5 else "NEG", float(ppos)))
        return out


# ====== SVM (utama) & IndoBERT (second-opinion) ======
# Catatan: BertLabeler diambil dari rakerwil/sentimen.py (wrapper IndoBERT)
_SVM_OK = True
_BERT_OK = True
try:
    from .ml_svm import SvmLabeler
    _svm = SvmLabeler(path=SVM_MODEL_PATH, pos_thr=POS_THR, neg_thr=NEG_THR)
except Exception as e:
    print("[services] SVM init error:", e)
    _SVM_OK = False
    _svm = None

try:
    from .sentimen import BertLabeler  # gunakan file kamu yang sudah ada
    _bert = BertLabeler(model_id=INDOBERT_MODEL_ID, pos_thr=POS_THR, neg_thr=NEG_THR)
except Exception as e:
    print("[services] BERT init error:", e)
    _BERT_OK = False
    _bert = None

def _join_text(a: Optional[str], h: Optional[str], c: Optional[str]) -> str:
    a = (a or "").strip(); h = (h or "").strip(); c = (c or "").strip()
    return f"Aksi: {a} [SEP] Highlight: {h} [SEP] Kritik: {c}"

def _label_from_p(p: float) -> str:
    if p >= POS_THR: return "POS"
    if p <= NEG_THR: return "NEG"
    return "AMB"

def _predict_svm_first(row: Dict) -> Tuple[str, float, str, Optional[Dict]]:
    """
    Cascade: SVM → (kalau ragu) IndoBERT.
    Return: (final_label, final_p, source, bert_debug)
    """
    # Jika SVM tidak tersedia, lompat ke BERT langsung
    if not _SVM_OK or _svm is None:
        if _BERT_OK and _bert is not None:
            b = _bert.predict(row.get("one_word"), row.get("memorable_moment"), row.get("negative_feedback"))
            return _label_from_p(b.p_pos), float(b.p_pos), "BERT_ONLY", {"p_pos": b.p_pos, "label": b.label}
        # fallback terakhir: SafeIndoBert
        pipe = SafeIndoBert()
        lbl, p = pipe.predict_proba([row.get("review_text") or ""])[0]
        return (lbl, float(p), "SAFE_FALLBACK", None)

    # 1) SVM dulu (utama)
    s = _svm.predict(row.get("one_word"), row.get("memorable_moment"), row.get("negative_feedback"))
    if s.p_pos >= SVM_POS_STRONG:
        return ("POS", float(s.p_pos), "SVM_STRONG", None)
    if s.p_pos <= SVM_NEG_STRONG:
        return ("NEG", float(s.p_pos), "SVM_STRONG", None)

    # 2) Zona ragu → coba BERT kalau ada
    if _BERT_OK and _bert is not None:
        b = _bert.predict(row.get("one_word"), row.get("memorable_moment"), row.get("negative_feedback"))
        agree = (b.label == s.label) or (b.label == "AMB") or (s.label == "AMB")
        if agree:
            w = 0.65  # bobot tetap lebih besar ke SVM
        else:
            d = 1.0 - abs(s.p_pos - 0.5) * 2.0  # 0..1 (1 = sangat ragu)
            w = max(0.45, min(0.75, 0.75 - 0.25 * d))
        final_p = w * s.p_pos + (1 - w) * b.p_pos
        final_label = _label_from_p(final_p)
        return (final_label, float(final_p), "CASCADE(SVM→BERT)", {"p_pos": b.p_pos, "label": b.label})

    # 3) BERT tidak tersedia → pakai SVM saja
    return (_label_from_p(s.p_pos), float(s.p_pos), "SVM_ONLY", None)


# ====== ATTACH SENTIMENT (revisi ke SVM-first cascade) ======
# rakerwil/services.py  — ganti fungsi attach_sentiment saja
from .sentiment_service import SentimentService

def attach_sentiment(rows: List[Dict]) -> List[Dict]:
    """
    Utamakan prediksi dari notebook export (jika ada).
    Sisanya: gunakan SentimentService (SVM → fallback IndoBERT).
    """
    nb = _load_notebook_predictions()
    if nb is not None and not nb.empty:
        nb_idx = {(str(rid)): i for i, rid in enumerate(nb["id"].astype(str).fillna(""))}
        for r in rows:
            key = str(r.get("id") or "")
            if key in nb_idx:
                row = nb.iloc[nb_idx[key]]
                r["sentiment"] = (row.get("sentiment") or None)
                r["prob_pos"] = float(row.get("prob_pos", 0.5)) if pd.notna(row.get("prob_pos")) else None
            else:
                r.setdefault("sentiment", None)
                r.setdefault("prob_pos", None)
    else:
        # kalau tidak ada notebook pred, kosongkan supaya diprediksi oleh service
        for r in rows:
            r.setdefault("sentiment", None)
            r.setdefault("prob_pos", None)

    # prediksi yang masih kosong → lewat SVM, fallback IndoBERT
    need = [r for r in rows if not r.get("sentiment")]
    if need:
        svc = SentimentService(
            svm_path=getattr(settings, "SVM_MODEL_PATH", None),
            indobert_name=getattr(settings, "INDOBERT_MODEL_NAME", None),
        )
        texts = [(n.get("review_text") or "").strip() for n in need]
        preds = svc.predict_many(texts)
        for r, (lbl, p) in zip(need, preds):
            r["sentiment"] = lbl
            r["prob_pos"] = float(p)

    # Normalisasi label dan prob
    for r in rows:
        lbl = (r.get("sentiment") or "").upper()
        p = r.get("prob_pos", None)
        if lbl not in ("POS", "NEG", "AMB"):
            # fallback dari prob
            if p is None:
                lbl = "AMB"
                p = 0.5
            else:
                lbl = "POS" if p >= 0.60 else ("NEG" if p <= 0.40 else "AMB")
        r["sentiment"] = lbl
        r["prob_pos"] = float(p if p is not None else 0.5)
    return rows



# ====== Geo & aggregasi ======
def to_province(area: str) -> str:
    if not area:
        return "DKI JAKARTA"  # fallback
    a = area.strip().upper()
    # alias cepat
    if a in ALIAS_TO_PROVINCE:
        return ALIAS_TO_PROVINCE[a]
    # cocok langsung
    if a in PROVINCE_COORDS:
        return a
    # fuzzy sederhana
    for prov in PROVINCE_COORDS:
        if a in prov or prov in a:
            return prov
    return "DKI JAKARTA"

def aggregate_by_province(rows: List[Dict]) -> List[Dict]:
    agg = {p: {"province": p, "pos": 0, "neg": 0} for p in PROVINCE_COORDS}
    for r in rows:
        prov = to_province(r.get("area"))
        lab = (r.get("sentiment") or "POS").upper()
        if lab == "NEG":
            agg[prov]["neg"] += 1
        else:
            # POS dan AMB dihitung ke positif untuk peta sederhana
            agg[prov]["pos"] += 1
    out = []
    for p, v in agg.items():
        lat, lng = PROVINCE_COORDS[p]
        v["lat"] = lat; v["lng"] = lng
        v["total"] = v["pos"] + v["neg"]
        out.append(v)
    return out

def trend_by_date(rows: List[Dict]) -> Tuple[list, list, list]:
    per_date = {}
    for r in rows:
        d = r.get("date") or ""
        if not d or d.lower() in ("none", "nan"):
            continue
        per_date.setdefault(d, {"pos": 0, "neg": 0})
        lab = (r.get("sentiment") or "POS").upper()
        if lab == "NEG":
            per_date[d]["neg"] += 1
        else:
            per_date[d]["pos"] += 1
    dates = sorted(per_date.keys())
    pos = [per_date[d]["pos"] for d in dates]
    neg = [per_date[d]["neg"] for d in dates]
    return dates, pos, neg
