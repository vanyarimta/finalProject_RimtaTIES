# rakerwil/views.py
import json, csv
from datetime import datetime, timedelta
from collections import defaultdict

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import user_passes_test
from django.core.serializers.json import DjangoJSONEncoder
from django.db.models import Avg, Count, Q
from django.http import HttpResponse, JsonResponse, Http404
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST
from django.views.decorators.csrf import ensure_csrf_cookie
from django.utils.timezone import localtime

from .models import SurveyResponse


# ------------ orchestrator SVM→BERT (baru dipakai di sini) ------------
# Adapter fungsional: mengembalikan dict {label, p_pos, ...}
from .sentiment_service import predict_sentiment as svc_predict


# ======================================================
# A. PROVINSI + NORMALISASI AREA (hanya daftar yang dipakai)
# ======================================================

PROVINCE_COORDS = {
    "ACEH": (5.55, 95.32),
    "SUMATERA UTARA": (3.59, 98.67),
    "SUMATERA BARAT": (-0.95, 100.35),
    "RIAU": (0.51, 101.45),
    "JAMBI": (-1.60, 103.61),
    "SUMATERA SELATAN": (-3.00, 104.76),
    "LAMPUNG": (-5.43, 105.27),
    "BANGKA BELITUNG": (-2.13, 106.11),
    "DKI JAKARTA": (-6.20, 106.82),
    "BANTEN": (-6.12, 106.15),
    "JAWA BARAT": (-6.90, 107.62),
    "JAWA TENGAH": (-7.01, 110.40),
    "DI YOGYAKARTA": (-7.80, 110.37),
    "JAWA TIMUR": (-7.25, 112.75),
    "BALI": (-8.65, 115.22),
    "NUSA TENGGARA BARAT": (-8.58, 116.10),
    "NUSA TENGGARA TIMUR": (-10.18, 123.60),
    "KALIMANTAN BARAT": (-0.02, 109.34),
    "KALIMANTAN SELATAN": (-3.32, 114.59),
    "KALIMANTAN TIMUR": (0.54, 117.15),
    "KALIMANTAN UTARA": (3.30, 117.62),
    "SULAWESI UTARA": (1.49, 124.84),
    "SULAWESI SELATAN": (-5.14, 119.41),
    "SULAWESI TENGGARA": (-4.00, 122.52),
}
PROVINCES = list(PROVINCE_COORDS.keys())

ALIASES = {
    "KALBAR": "KALIMANTAN BARAT",
    "KALTENG": "KALIMANTAN TENGAH",
    "KALSEL": "KALIMANTAN SELATAN",
    "KALTIM": "KALIMANTAN TIMUR",
    "KALTARA": "KALIMANTAN UTARA",
    "JABAR": "JAWA BARAT",
    "JATENG": "JAWA TENGAH",
    "JATIM": "JAWA TIMUR",
    "DIY": "DI YOGYAKARTA",
    "DKI": "DKI JAKARTA",
    "NTB": "NUSA TENGGARA BARAT",
    "NTT": "NUSA TENGGARA TIMUR",
    "BABEL": "BANGKA BELITUNG",
    "SULUT": "SULAWESI UTARA",
    "SULTENG": "SULAWESI TENGAH",
    "SULSEL": "SULAWESI SELATAN",
    "SULTRA": "SULAWESI TENGGARA",
    "SULBAR": "SULAWESI BARAT",
    "MALUT": "MALUKU UTARA",
    "PAPBAR": "PAPUA BARAT",
    "PBD": "PAPUA BARAT DAYA",
    "DAERAH ISTIMEWA YOGYAKARTA": "DI YOGYAKARTA",
    "DKI JKT": "DKI JAKARTA",
    "RIAU KEPULAUAN": "KEPULAUAN RIAU",
}

def normalize_area(raw: str) -> str:
    """Samakan ejaan/alias; hasil akhirnya uppercase."""
    if not raw:
        return "UNKNOWN"
    s = "".join(ch for ch in str(raw).upper().strip()
                if ch.isalnum() or ch.isspace() or ch == "-")
    s = " ".join(s.split())
    if s in ALIASES:
        s = ALIASES[s]
    if s in PROVINCE_COORDS:
        return s
    t = s.split()
    if "YOGYAKARTA" in t: return "DI YOGYAKARTA"
    if "JAKARTA" in t: return "DKI JAKARTA"
    if "BANGKA" in t and "BELITUNG" in t: return "BANGKA BELITUNG"
    if "KALIMANTAN" in t:
        if "BARAT" in t: return "KALIMANTAN BARAT"
        if "SELATAN" in t: return "KALIMANTAN SELATAN"
        if "TIMUR" in t: return "KALIMANTAN TIMUR"
        if "UTARA" in t: return "KALIMANTAN UTARA"
    if "JAWA" in t:
        if "BARAT" in t: return "JAWA BARAT"
        if "TENGAH" in t: return "JAWA TENGAH"
        if "TIMUR" in t: return "JAWA TIMUR"
    if "SULAWESI" in t:
        if "UTARA" in t: return "SULAWESI UTARA"
        if "SELATAN" in t: return "SULAWESI SELATAN"
        if "TENGGARA" in t: return "SULAWESI TENGGARA"
    if "NUSA" in t and "TENGGARA" in t:
        if "BARAT" in t: return "NUSA TENGGARA BARAT"
        if "TIMUR" in t: return "NUSA TENGGARA TIMUR"
    return s  # di luar daftar → dianggap UNKNOWN saat agregasi


# ========================================
# B. UTIL TEKS (tetap, untuk keyword/wordcloud)
# ========================================
STOPWORDS_ID = {
    "yang","dan","di","ke","dari","untuk","pada","saat","ada","itu","ini",
    "karena","dengan","kami","kita","saya","aku","dia","mereka","atau",
    "agar","kan","nya","pun","jadi","udah","banget","sih","kok",
}

def extract_keywords(text: str, topk: int = 8):
    if not text:
        return []
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text.lower())
    freq = {}
    for w in s.split():
        if len(w) < 3 or w in STOPWORDS_ID:
            continue
        freq[w] = freq.get(w, 0) + 1
    return [k for k, _ in sorted(freq.items(), key=lambda x: -x[1])[:topk]]


def is_admin(user):
    return user.is_authenticated and user.is_staff

def _get_dt(obj):
    return getattr(obj, "filled_at", None) or getattr(obj, "created_at", None)

def _present_fields(model, base_fields, maybe_fields=None):
    maybe_fields = maybe_fields or []
    model_field_names = {f.name for f in model._meta.fields}
    out = [f for f in base_fields + maybe_fields if f in model_field_names]
    return out

def _safe_int(*vals):
    for v in vals:
        if v is None:
            continue
        s = str(v).strip()
        if not s:
            continue
        try:
            return int(s)
        except Exception:
            pass
    return None


# ==========================
# C. AUTH & HOME
# ==========================
def home_redirect(request):
    return redirect("rakerwil:form_input")

def login_view(request):
    if request.method == "POST":
        u = request.POST.get("username", "").strip()
        p = request.POST.get("password", "")
        user = authenticate(request, username=u, password=p)
        if user and user.is_staff:
            login(request, user)
            return redirect("rakerwil:admin_dashboard")
        messages.error(request, "Only admin/staff can log in.")
    return render(request, "rakerwil/login.html")

def logout_view(request):
    logout(request)
    return redirect("rakerwil:login")


# ==========================
# D. FORM INPUT (public)
# ==========================
def form_input(request):
    from django.urls import reverse

    if request.method == "POST":
        area = normalize_area(request.POST.get("area"))
        rating = request.POST.get("rating") or None
        try:
            rating = float(rating) if rating not in (None, "", "NaN") else None
        except Exception:
            rating = None

        def to_int(x):
            try:
                return int(x)
            except Exception:
                return None
        survey_month = to_int(request.POST.get("survey_month"))
        survey_year  = to_int(request.POST.get("survey_year"))
        if not (survey_month and 1 <= survey_month <= 12):
            survey_month = None
        if not (survey_year and 2000 <= survey_year <= 2100):
            survey_year = None

        one_word = (request.POST.get("one_word") or "").strip() or None
        memorable_moment = (request.POST.get("memorable_moment") or "").strip() or None
        review = (request.POST.get("review") or "").strip() or None

        # --- PREDIKSI via orchestrator (SVM-first → BERT kalau ragu)
        out = svc_predict({
            "overall_rating": rating,
            "one_word": one_word,
            "memorable_moment": memorable_moment,
            "negative_feedback": review,
        })
        label, prob_pos = out["label"], out["p_pos"]

        SurveyResponse.objects.create(
            area=area if area in PROVINCES else "UNKNOWN",
            overall_rating=rating,
            one_word=one_word,
            memorable_moment=memorable_moment,
            negative_feedback=review,
            sentiment=label,
            prob_pos=prob_pos,
            survey_month=survey_month,
            survey_year=survey_year,
        )

        return redirect(f"{reverse('rakerwil:form_input')}?thanks=1")

    show_thanks = (request.GET.get("thanks") == "1")
    return render(request, "rakerwil/form_input.html", {
        "provinces": PROVINCES,
        "show_thanks": show_thanks,
    })


# --- Heuristik konsistensi rating vs teks (tetap; dipakai di halaman detail) ---
POS_HINT = {"bagus","baik","mantap","lancar","jelas","menarik","oke","puas","seru"}
NEG_HINT = {"jelek","buruk","kurang","macet","telat","lambat","ribet","kecewa","mahal","tidak"}

def _consistency_predict(
    rating: float | None,
    one_word: str = "",
    memorable: str = "",
    review: str = "",
    base_label: str = "AMB",
    base_prob_pos: float = 0.5):
    if rating is None:
        s_rate = 0.0
        rate_desc = "rating kosong"
    else:
        s_rate = max(-1.0, min(1.0, (float(rating) - 5.5) / 4.5))
        if rating >= 8: rate_desc = f"rating tinggi ({rating})"
        elif rating >= 6: rate_desc = f"rating cukup ({rating})"
        elif rating >= 4: rate_desc = f"rating sedang ({rating})"
        else: rate_desc = f"rating rendah ({rating})"

    L = (base_label or "AMB").upper()
    p = float(base_prob_pos or 0.5)
    if L == "POS": s_txt = max(0.0, min(1.0, (p - 0.5) / 0.5))
    elif L == "NEG": s_txt = -max(0.0, min(1.0, ((1 - p) - 0.5) / 0.5))
    else: s_txt = 0.0

    txt_all = " ".join([one_word or "", memorable or "", review or ""]).lower()
    hint = 0
    hint += sum(1 for w in POS_HINT if w in txt_all)
    hint -= sum(1 for w in NEG_HINT if w in txt_all)
    s_hint = 0.15 * (1 if hint > 0 else (-1 if hint < 0 else 0))
    s_txt = max(-1.0, min(1.0, s_txt + s_hint))

    sim = 1.0 - (abs(s_rate - s_txt) / 2.0)
    sim = max(0.0, min(1.0, sim))
    score_pct = int(round(sim * 100))

    if score_pct >= 70:
        label, color = "Sesuai", "success"
    elif score_pct >= 40:
        label, color = "Meragukan", "warning"
    else:
        label, color = "Tidak Sesuai", "danger"

    txt_desc = "teks cenderung positif" if s_txt > 0.2 else ("teks cenderung negatif" if s_txt < -0.2 else "teks netral/ambigu")
    note = f"{rate_desc}; {txt_desc}"

    return {"label": label, "color": color, "score": score_pct, "note": note}


# ==========================
# E. ADMIN DASHBOARD (opsional)
# ==========================
@user_passes_test(is_admin, login_url="login")
def admin_dashboard(request):
    qs = SurveyResponse.objects.only(
        "area","sentiment","prob_pos",
        "negative_feedback","memorable_moment","one_word",
        "overall_rating","created_at"
    )
    total = qs.count()
    pos = qs.filter(sentiment="POS").count()
    neg = qs.filter(sentiment="NEG").count()
    vals = [r.overall_rating for r in qs if getattr(r,"overall_rating",None) is not None]
    avg_rating = round(sum(vals)/len(vals),2) if vals else 0.0

    agg = {p: {"pos":0,"neg":0,"amb":0} for p in PROVINCES}
    unknown = {"pos":0,"neg":0,"amb":0}
    for r in qs:
        prov = normalize_area(getattr(r,"area","") or "")
        bucket = agg.get(prov, unknown)
        lbl = (r.sentiment or "AMB").upper()
        if lbl == "POS": bucket["pos"] += 1
        elif lbl == "NEG": bucket["neg"] += 1
        else: bucket["amb"] += 1
    rows = []
    for prov in PROVINCES:
        p,n,a = agg[prov]["pos"], agg[prov]["neg"], agg[prov]["amb"]
        tot = p+n+a
        lat,lng = PROVINCE_COORDS[prov]
        ratio = (p/tot) if tot else 0.0
        rows.append({"prov":prov,"lat":lat,"lng":lng,"pos":p,"neg":n,"amb":a,"total":tot,"ratio":ratio})
    if unknown["pos"]+unknown["neg"]+unknown["amb"]>0:
        tot = unknown["pos"]+unknown["neg"]+unknown["amb"]
        rows.append({"prov":"UNKNOWN","lat":-2.5,"lng":118.0,
                     "pos":unknown["pos"],"neg":unknown["neg"],"amb":unknown["amb"],
                     "total":tot,"ratio":(unknown["pos"]/tot)})

    per_date = {}
    for r in qs:
        dt = _get_dt(r)
        if not dt:
            continue
        key = dt.date().isoformat()
        d = per_date.setdefault(key, {"pos":0,"neg":0})
        if (r.sentiment or "AMB").upper()=="POS": d["pos"] += 1
        elif (r.sentiment or "AMB").upper()=="NEG": d["neg"] += 1
    dkeys = sorted(per_date.keys())
    trend_pos = [per_date[k]["pos"] for k in dkeys]
    trend_neg = [per_date[k]["neg"] for k in dkeys]

    def row_text(x): 
        return " ".join(filter(None,[x.negative_feedback,x.memorable_moment,x.one_word]))
    tokens_pos,tokens_neg = {},{}
    for r in qs:
        txt = (row_text(r) or "").lower()
        clean = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in txt)
        for w in clean.split():
            if len(w)<3 or w in STOPWORDS_ID:
                continue
            if (r.sentiment or "AMB").upper()=="POS":
                tokens_pos[w] = tokens_pos.get(w,0)+1
            elif (r.sentiment or "AMB").upper()=="NEG":
                tokens_neg[w] = tokens_neg.get(w,0)+1
    wc_pos = sorted(tokens_pos.items(), key=lambda x:-x[1])[:60]
    wc_neg = sorted(tokens_neg.items(), key=lambda x:-x[1])[:60]

    ctx = {
        "cards":{"total":total,"pos":pos,"neg":neg,"avg_rating":avg_rating},
        "map_data_json": json.dumps(rows),
        "trend_labels_json": json.dumps(dkeys),
        "trend_pos_json": json.dumps(trend_pos),
        "trend_neg_json": json.dumps(trend_neg),
        "wc_pos_json": json.dumps(wc_pos),
        "wc_neg_json": json.dumps(wc_neg),
    }
    return render(request, "rakerwil/dashboard_admin.html", ctx)


# ==========================
# F. FEEDBACK (monitoring cepat)
# ==========================
@user_passes_test(is_admin, login_url="login")
def feedback_detail(request):
    base = [
        "id", "area", "overall_rating",
        "sentiment", "prob_pos",
        "negative_feedback", "memorable_moment", "one_word",
        "created_at",
    ]
    maybe = [
        "survey_year", "survey_month",
        "periode_tahun", "periode_bulan",
        "year", "month",
        "filled_at",
    ]
    only_fields = _present_fields(SurveyResponse, base, maybe)

    qs = (SurveyResponse.objects
          .all()
          .order_by("-id")
          .only(
            "id", "area",
            "overall_rating", "sentiment", "prob_pos",
            "negative_feedback", "memorable_moment", "one_word",
            "created_at",
            "survey_year", "survey_month",
        ))


    pos = qs.filter(sentiment="POS").count()
    neg = qs.filter(sentiment="NEG").count()

    today = datetime.utcnow().date()
    start = today - timedelta(days=13)
    per_day = {(start + timedelta(days=i)).isoformat(): {"pos": 0, "neg": 0} for i in range(14)}
    for r in qs:
        dt = _get_dt(r)
        if not dt:
            continue
        key = dt.date().isoformat()
        if key in per_day:
            lab = (r.sentiment or "AMB").upper()
            if lab == "POS":
                per_day[key]["pos"] += 1
            elif lab == "NEG":
                per_day[key]["neg"] += 1
    trend_labels = list(per_day.keys())
    trend_pos = [per_day[k]["pos"] for k in trend_labels]
    trend_neg = [per_day[k]["neg"] for k in trend_labels]

    agg = {}
    for r in qs:
        prov = normalize_area(r.area)
        d = agg.setdefault(prov, {"pos": 0, "neg": 0, "amb": 0})
        lab = (r.sentiment or "AMB").upper()
        if lab == "POS":
            d["pos"] += 1
        elif lab == "NEG":
            d["neg"] += 1
        else:
            d["amb"] += 1
    top10 = sorted(agg.items(), key=lambda kv: -(kv[1]["pos"] + kv[1]["neg"] + kv[1]["amb"]))[:10]
    bar_labels = [k for k, _ in top10]
    bar_pos = [v["pos"] for _, v in top10]
    bar_neg = [v["neg"] for _, v in top10]
    bar_amb = [v["amb"] for _, v in top10]

    def row_text(x):
        return " ".join(filter(None, [x.negative_feedback, x.memorable_moment, x.one_word]))
    tpos, tneg = {}, {}
    for r in qs:
        txt = (row_text(r) or "").lower()
        clean = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in txt)
        for w in clean.split():
            if len(w) < 3 or w in STOPWORDS_ID:
                continue
            lab = (r.sentiment or "AMB").upper()
            if lab == "POS":
                tpos[w] = tpos.get(w, 0) + 1
            elif lab == "NEG":
                tneg[w] = tneg.get(w, 0) + 1
    wc_pos = sorted(tpos.items(), key=lambda x: -x[1])[:60]
    wc_neg = sorted(tneg.items(), key=lambda x: -x[1])[:60]

    def _get_period_ints(obj):
        m = (getattr(obj, "survey_month", None)
             or getattr(obj, "periode_bulan", None)
             or getattr(obj, "month", None))
        y = (getattr(obj, "survey_year", None)
             or getattr(obj, "periode_tahun", None)
             or getattr(obj, "year", None))
        try:
            m = int(m) if m is not None and str(m).strip() != "" else None
        except Exception:
            m = None
        try:
            y = int(y) if y is not None and str(y).strip() != "" else None
        except Exception:
            y = None
        return m, y

    rows = []
    for r in qs:
        dt = _get_dt(r)
        date_str = dt.strftime("%Y-%m-%d %H:%M") if dt else ""

        m, y = _get_period_ints(r)
        text = r.negative_feedback or r.memorable_moment or r.one_word or ""

        pred = _consistency_predict(
            rating=r.overall_rating,
            one_word=(r.one_word or ""),
            memorable=(r.memorable_moment or ""),
            review=(r.negative_feedback or ""),
            base_label=(r.sentiment or "AMB"),
            base_prob_pos=(r.prob_pos or 0.5),
        )

        rows.append({
            "id": r.id,
            "date": date_str,
            "area": normalize_area(r.area),
            "rating": r.overall_rating,
            "sentiment": (r.sentiment or "AMB").upper(),
            "prob_pos": round(float(r.prob_pos or 0.5), 2),
            "one_word": r.one_word or "",
            "memorable": r.memorable_moment or "",
            "review": text,
            "kw": extract_keywords(text, topk=8),

            "survey_month": m,
            "survey_year": y,

            "predict_label": pred["label"],
            "predict_score": pred["score"],
            "predict_color": pred["color"],
            "predict_note": pred["note"],
        })

    if request.GET.get("export") == "csv":
        resp = HttpResponse(content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="feedback_export.csv"'
        w = csv.writer(resp)
        w.writerow([
            "ID", "Tanggal", "PeriodeBulan", "PeriodeTahun", "Area",
            "Rating", "Sentimen", "ProbPOS",
            "OneWord", "Berkesan", "Review",
            "PredictLabel", "PredictScore", "PredictNote",
        ])
        for r in rows:
            w.writerow([
                r["id"], r["date"], r.get("survey_month") or "",
                r.get("survey_year") or "", r["area"],
                r["rating"], r["sentiment"], r["prob_pos"],
                r["one_word"], r["memorable"], r["review"],
                r["predict_label"], r["predict_score"], r["predict_note"],
            ])
        return resp

    ctx = {
        "donut_json": json.dumps({"pos": pos, "neg": neg}),
        "trend_labels_json": json.dumps(trend_labels),
        "trend_pos_json": json.dumps(trend_pos),
        "trend_neg_json": json.dumps(trend_neg),
        "bar_labels_json": json.dumps(bar_labels),
        "bar_pos_json": json.dumps(bar_pos),
        "bar_neg_json": json.dumps(bar_neg),
        "bar_amb_json": json.dumps(bar_amb),
        "wc_pos_json": json.dumps(wc_pos),
        "wc_neg_json": json.dumps(wc_neg),
        "rows_json": json.dumps(rows, ensure_ascii=False),
        "provinces": PROVINCES,
    }
    return render(request, "rakerwil/feedback_detail.html", ctx)


# --------- UTIL JSON ---------
def _json_ok(msg="ok", **extra):
    data = {"ok": True, "message": msg}
    data.update(extra)
    return JsonResponse(data)

def _json_err(msg="error", status=400, **extra):
    data = {"ok": False, "message": msg}
    data.update(extra)
    return JsonResponse(data, status=status)


# ==========================
# G. EXPLORER (analisis mendalam)
# ==========================
BEST_THRESHOLD = 0.60
AMBIG_BAND     = 0.10

def _label_effective(sentiment, prob):
    s = (sentiment or "AMB").upper()
    if s in {"POS","NEG"}: return s
    p = 0.5 if prob is None else float(prob)
    lo, hi = BEST_THRESHOLD - AMBIG_BAND/2, BEST_THRESHOLD + AMBIG_BAND/2
    if p >= hi: return "POS"
    if p <= lo: return "NEG"
    return "AMB"

def _rating_score(r):
    try: x = float(r)
    except Exception: return 0.0
    return max(-1.0, min(1.0, (x - 5.5) / 4.5))

def _sent_score(lbl, prob):
    p = 0.5 if prob is None else float(prob)
    if lbl == "POS": return max(0.0, min(1.0, (p - 0.5) / 0.5))
    if lbl == "NEG": return -max(0.0, min(1.0, ((1 - p) - 0.5) / 0.5))
    return 0.0

def _consistency_pct_row(rd: dict) -> int:
    eff = _label_effective(rd.get("sentiment"), rd.get("prob_pos"))
    s_r = _rating_score(rd.get("rating"))
    s_t = _sent_score(eff, rd.get("prob_pos"))
    sim = 1 - abs(s_r - s_t) / 2
    return round(max(0.0, min(1.0, sim)) * 100)

@ensure_csrf_cookie
@user_passes_test(is_admin, login_url="login")
def explorer(request):
    base = [
        "id", "area", "overall_rating",
        "sentiment", "prob_pos",
        "negative_feedback", "memorable_moment", "one_word",
        "created_at", "filled_at",
    ]
    maybe = ["survey_month","survey_year","periode_bulan","periode_tahun","month","year"]
    only_fields = _present_fields(SurveyResponse, base, maybe)

    qs = SurveyResponse.objects.all().only(*only_fields).order_by("-id")

    rows = []
    for r in qs.iterator():
        dt = getattr(r, "filled_at", None) or getattr(r, "created_at", None)
        if dt: dt = localtime(dt)

        m = _safe_int(getattr(r, "survey_month", None),
                      getattr(r, "periode_bulan", None),
                      getattr(r, "month", None))
        y = _safe_int(getattr(r, "survey_year", None),
                      getattr(r, "periode_tahun", None),
                      getattr(r, "year", None))
        if (not m or not y) and dt:
            m = m or dt.month
            y = y or dt.year

        rows.append({
            "id": r.id,
            "date": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
            "area": normalize_area(getattr(r, "area", "") or ""),
            "rating": getattr(r, "overall_rating", None),
            "sentiment": (getattr(r, "sentiment", "AMB") or "AMB").upper(),
            "prob_pos": round(float(getattr(r, "prob_pos", 0) or 0), 2),
            "one_word": getattr(r, "one_word", "") or "",
            "memorable": getattr(r, "memorable_moment", "") or "",
            "review": getattr(r, "negative_feedback", None)
                       or getattr(r, "memorable_moment", None)
                       or getattr(r, "one_word", None) or "",
            "survey_month": m,
            "survey_year": y,
        })

    areas_from_data = sorted({rd["area"] for rd in rows if rd.get("area")})
    ctx = {
        "rows_json": json.dumps(rows, cls=DjangoJSONEncoder, ensure_ascii=False),
        "areas_master_json": json.dumps(PROVINCES, cls=DjangoJSONEncoder, ensure_ascii=False),
        "areas_json": json.dumps(areas_from_data, cls=DjangoJSONEncoder, ensure_ascii=False),
        "best_threshold": BEST_THRESHOLD,
        "ambig_band": AMBIG_BAND,
        "year_options": [2020, 2021, 2022, 2023, 2024, 2025],
        "nav_active": "explorer",
    }

    return render(request, "rakerwil/explorer.html", ctx)

# rakerwil/views.py (potongan yang kamu butuhkan untuk OVERVIEW)

import json
from collections import defaultdict
from datetime import datetime

from django.contrib.auth.decorators import user_passes_test
from django.core.serializers.json import DjangoJSONEncoder
from django.shortcuts import render

from .models import SurveyResponse

# --- kalau sudah ada di filemu, bagian ini boleh di-skip ---
def is_admin(user):
    return user.is_authenticated and user.is_staff

def _get_dt(obj):
    """Ambil datetime yang tersedia (filled_at > created_at), atau None."""
    return getattr(obj, "filled_at", None) or getattr(obj, "created_at", None)

# Koordinat (lat,lng) untuk marker peta per provinsi yang kamu pakai
PROVINCE_COORDS = {
    "ACEH": (5.55, 95.32),
    "SUMATERA UTARA": (3.59, 98.67),
    "SUMATERA BARAT": (-0.95, 100.35),
    "RIAU": (0.51, 101.45),
    "JAMBI": (-1.60, 103.61),
    "SUMATERA SELATAN": (-3.00, 104.76),
    "LAMPUNG": (-5.43, 105.27),
    "BANGKA BELITUNG": (-2.13, 106.11),
    "DKI JAKARTA": (-6.20, 106.82),
    "BANTEN": (-6.12, 106.15),
    "JAWA BARAT": (-6.90, 107.62),
    "JAWA TENGAH": (-7.01, 110.40),
    "DI YOGYAKARTA": (-7.80, 110.37),
    "JAWA TIMUR": (-7.25, 112.75),
    "BALI": (-8.65, 115.22),
    "NUSA TENGGARA BARAT": (-8.58, 116.10),
    "NUSA TENGGARA TIMUR": (-10.18, 123.60),
    "KALIMANTAN BARAT": (-0.02, 109.34),
    "KALIMANTAN TENGAH": (-2.21, 113.92),
    "KALIMANTAN SELATAN": (-3.32, 114.59),
    "KALIMANTAN TIMUR": (0.54, 117.15),
    "KALIMANTAN UTARA": (3.30, 117.62),
    "SULAWESI UTARA": (1.49, 124.84),
    "SULAWESI TENGAH": (-0.90, 119.86),
    "SULAWESI SELATAN": (-5.14, 119.41),
    "SULAWESI TENGGARA": (-4.00, 122.52),
}
PROVINCES = list(PROVINCE_COORDS.keys())

ALIASES = {
    "JABAR": "JAWA BARAT", "JATENG": "JAWA TENGAH", "JATIM": "JAWA TIMUR",
    "DIY": "DI YOGYAKARTA", "DKI": "DKI JAKARTA", "NTB": "NUSA TENGGARA BARAT",
    "NTT": "NUSA TENGGARA TIMUR", "KALBAR": "KALIMANTAN BARAT",
    "KALTENG": "KALIMANTAN TENGAH", "KALSEL": "KALIMANTAN SELATAN",
    "KALTIM": "KALIMANTAN TIMUR", "KALTARA": "KALIMANTAN UTARA",
    "SULUT": "SULAWESI UTARA", "SULTENG": "SULAWESI TENGAH",
    "SULSEL": "SULAWESI SELATAN", "SULTRA": "SULAWESI TENGGARA",
    "BABEL": "BANGKA BELITUNG",
}

def normalize_area(raw: str) -> str:
    if not raw:
        return "UNKNOWN"
    s = "".join(ch for ch in str(raw).upper().strip()
                if ch.isalnum() or ch.isspace() or ch == "-")
    s = " ".join(s.split())
    s = ALIASES.get(s, s)
    # heuristik singkat
    if s in PROVINCE_COORDS: return s
    if "YOGYAKARTA" in s: return "DI YOGYAKARTA"
    if "JAKARTA" in s: return "DKI JAKARTA"
    if "BANGKA" in s and "BELITUNG" in s: return "BANGKA BELITUNG"
    if "KALIMANTAN" in s:
        for k in ("BARAT","TENGAH","SELATAN","TIMUR","UTARA"):
            if k in s: return f"KALIMANTAN {k}"
    if "JAWA" in s:
        for k in ("BARAT","TENGAH","TIMUR"):
            if k in s: return f"JAWA {k}"
    if "SULAWESI" in s:
        for k in ("UTARA","TENGAH","SELATAN","TENGGARA"):
            if k in s: return f"SULAWESI {k}"
    if "NUSA" in s and "TENGGARA" in s:
        if "BARAT" in s: return "NUSA TENGGARA BARAT"
        if "TIMUR" in s: return "NUSA TENGGARA TIMUR"
    return "UNKNOWN"
# --- sampai sini helper opsional ---

@user_passes_test(is_admin, login_url="login")
def overview(request):
    """
    Menyediakan semua context yang dipakai template Overview — 1-Look.
    """
    qs = (
        SurveyResponse.objects
        .all()
        .only(
            "id", "area",
            "overall_rating", "sentiment", "prob_pos",
            "negative_feedback", "memorable_moment", "one_word",
            "created_at", "filled_at",
            "survey_year", "survey_month",
        )
        .order_by("-id")
    )

    # KPI
    total = qs.count()
    pos   = qs.filter(sentiment="POS").count()
    neg   = qs.filter(sentiment="NEG").count()
    ratings = [r.overall_rating for r in qs if getattr(r, "overall_rating", None) is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else 0.0

    # ===== MAP DATA =====
    agg = {p: {"pos": 0, "neg": 0, "amb": 0} for p in PROVINCES}
    unknown = {"pos": 0, "neg": 0, "amb": 0}

    for r in qs:
        prov = normalize_area(getattr(r, "area", "") or "")
        bucket = agg.get(prov, unknown)
        lbl = (r.sentiment or "AMB").upper()
        if lbl == "POS": bucket["pos"] += 1
        elif lbl == "NEG": bucket["neg"] += 1
        else: bucket["amb"] += 1

    map_rows = []
    for prov in PROVINCES:
        p, n, a = agg[prov]["pos"], agg[prov]["neg"], agg[prov]["amb"]
        tot = p + n + a
        lat, lng = PROVINCE_COORDS[prov]
        ratio = (p / tot) if tot else 0.0
        map_rows.append({
            "prov": prov, "lat": float(lat), "lng": float(lng),
            "pos": int(p), "neg": int(n), "amb": int(a),
            "total": int(tot), "ratio": float(ratio),
        })
    if sum(unknown.values()):
        tot_u = unknown["pos"] + unknown["neg"] + unknown["amb"]
        map_rows.append({
            "prov": "UNKNOWN", "lat": -2.5, "lng": 118.0,
            "pos": int(unknown["pos"]), "neg": int(unknown["neg"]), "amb": int(unknown["amb"]),
            "total": int(tot_u), "ratio": float(unknown["pos"] / tot_u) if tot_u else 0.0,
        })

    # ===== TREN YoY + drill monthly =====
    per_year = defaultdict(lambda: {"pos": 0, "neg": 0})
    per_month_by_year = defaultdict(lambda: defaultdict(lambda: {"pos": 0, "neg": 0}))

    for r in qs:
        y = getattr(r, "survey_year", None)
        m = getattr(r, "survey_month", None)
        if not y or not m:
            dt = _get_dt(r)
            if not dt:
                continue
            y, m = dt.year, dt.month

        lbl = (r.sentiment or "AMB").upper()
        if lbl == "POS":
            per_year[y]["pos"] += 1
            per_month_by_year[y][m]["pos"] += 1
        elif lbl == "NEG":
            per_year[y]["neg"] += 1
            per_month_by_year[y][m]["neg"] += 1

    trend_year_labels = sorted(per_year.keys())
    trend_year_pos = [int(per_year[y]["pos"]) for y in trend_year_labels]
    trend_year_neg = [int(per_year[y]["neg"]) for y in trend_year_labels]

    MONTHS = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]
    trend_month_by_year = {
        int(y): {
            "labels": MONTHS,
            "pos": [int(per_month_by_year[y][i]["pos"]) for i in range(1, 13)],
            "neg": [int(per_month_by_year[y][i]["neg"]) for i in range(1, 13)],
        }
        for y in trend_year_labels
    }

    # ===== TOP 10 PROV (stacked pos/neg/amb) =====
    bar_agg = {}
    for r in qs:
        prov = normalize_area(getattr(r, "area", "") or "")
        d = bar_agg.setdefault(prov, {"pos": 0, "neg": 0, "amb": 0})
        lbl = (r.sentiment or "AMB").upper()
        if lbl == "POS": d["pos"] += 1
        elif lbl == "NEG": d["neg"] += 1
        else: d["amb"] += 1

    top10 = sorted(
        bar_agg.items(),
        key=lambda kv: -(kv[1]["pos"] + kv[1]["neg"] + kv[1]["amb"])
    )[:10]
    bar_labels = [k for k, _ in top10]
    bar_pos    = [int(v["pos"]) for _, v in top10]
    bar_neg    = [int(v["neg"]) for _, v in top10]
    bar_amb    = [int(v["amb"]) for _, v in top10]

    # ===== ROWS untuk Spotlight / Consistency =====
    rows = []
    for r in qs:
        review_txt = (
            getattr(r, "negative_feedback", None)
            or getattr(r, "memorable_moment", None)
            or getattr(r, "one_word", None)
            or ""
        )
        dt = _get_dt(r)
        rows.append({
            "id": r.id,
            "date": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
            "area": normalize_area(getattr(r, "area", "") or ""),
            "rating": getattr(r, "overall_rating", None),
            "sentiment": (getattr(r, "sentiment", "AMB") or "AMB").upper(),
            "prob_pos": float(getattr(r, "prob_pos", 0) or 0),
            "one_word": getattr(r, "one_word", "") or "",
            "memorable": getattr(r, "memorable_moment", "") or "",
            "review": review_txt,
            "survey_month": getattr(r, "survey_month", None),
            "survey_year": getattr(r, "survey_year", None),
        })

    # Params yang juga dipakai di template
    best_threshold = 0.60
    ambig_band     = 0.10

    ctx = {
        "cards": {"total": total, "pos": pos, "neg": neg, "avg_rating": avg_rating},

        "map_data_json": json.dumps(map_rows, cls=DjangoJSONEncoder),

        "trend_year_labels_json": json.dumps(trend_year_labels, cls=DjangoJSONEncoder),
        "trend_year_pos_json":    json.dumps(trend_year_pos,    cls=DjangoJSONEncoder),
        "trend_year_neg_json":    json.dumps(trend_year_neg,    cls=DjangoJSONEncoder),
        "trend_month_by_year_json": json.dumps(trend_month_by_year, cls=DjangoJSONEncoder),

        "bar_labels_json": json.dumps(bar_labels, cls=DjangoJSONEncoder),
        "bar_pos_json":    json.dumps(bar_pos,    cls=DjangoJSONEncoder),
        "bar_neg_json":    json.dumps(bar_neg,    cls=DjangoJSONEncoder),
        "bar_amb_json":    json.dumps(bar_amb,    cls=DjangoJSONEncoder),

        "rows_json": json.dumps(rows, ensure_ascii=False),

        "best_threshold": best_threshold,
        "ambig_band": ambig_band,

        "nav_active": "overview",
    }
    return render(request, "rakerwil/overview.html", ctx)



# --------- EDIT / UPDATE ---------
@user_passes_test(is_admin, login_url="login")
def feedback_edit(request, pk: int):
    try:
        obj = SurveyResponse.objects.get(pk=pk)
    except SurveyResponse.DoesNotExist:
        raise Http404("Respon tidak ditemukan")

    if request.method == "POST":
        area = normalize_area(request.POST.get("area"))
        def to_float(x):
            try:
                return float(x)
            except Exception:
                return None
        def to_int(x):
            try:
                return int(x)
            except Exception:
                return None

        rating = to_float(request.POST.get("overall_rating"))
        survey_month = to_int(request.POST.get("survey_month"))
        survey_year  = to_int(request.POST.get("survey_year"))
        one_word = (request.POST.get("one_word") or "").strip() or None
        memorable = (request.POST.get("memorable_moment") or "").strip() or None
        review = (request.POST.get("negative_feedback") or "").strip() or None

        if survey_month is not None and not (1 <= survey_month <= 12):
            survey_month = None
        if survey_year is not None and not (2000 <= survey_year <= 2100):
            survey_year = None

        obj.area = area if area in PROVINCES else "UNKNOWN"
        obj.overall_rating = rating
        obj.survey_month = survey_month
        obj.survey_year  = survey_year
        obj.one_word = one_word
        obj.memorable_moment = memorable
        obj.negative_feedback = review

        # --- PREDIKSI via orchestrator
        out = svc_predict({
            "overall_rating": rating,
            "one_word": one_word,
            "memorable_moment": memorable,
            "negative_feedback": review,
        })
        obj.sentiment = out["label"]
        obj.prob_pos  = out["p_pos"]

        obj.save()
        messages.success(request, f"Respon #{obj.id} berhasil diupdate.")
        return redirect("rakerwil:explorer")

    ctx = {
        "obj": obj,
        "provinces": PROVINCES,
        "months": [(i, m) for i, m in enumerate(
            ["-", "Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"]
        ) if i != 0],
    }
    return render(request, "rakerwil/feedback_edit.html", ctx)


# --------- DELETE (AJAX POST) ---------
@require_POST
@user_passes_test(is_admin, login_url="login")
def feedback_delete(request, pk: int):
    try:
        obj = SurveyResponse.objects.get(pk=pk)
    except SurveyResponse.DoesNotExist:
        return JsonResponse({"ok": False, "message": "Respon tidak ditemukan"}, status=404)
    obj.delete()
    return JsonResponse({"ok": True, "message": f"Respon #{pk} terhapus"})
