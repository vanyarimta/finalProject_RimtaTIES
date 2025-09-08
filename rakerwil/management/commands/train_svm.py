# rakerwil/management/commands/train_svm.py
from __future__ import annotations
import os
from typing import List

from django.core.management.base import BaseCommand, CommandError
from django.conf import settings

try:
    from rakerwil.models import SurveyResponse
except Exception:
    SurveyResponse = None


class Command(BaseCommand):
    help = "Train & save SVM sentiment model (TF-IDF + LinearSVC/Calibrated)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--outfile",
            type=str,
            default=os.path.join(settings.BASE_DIR, "svm_sentiment.pkl"),
            help="Path output model .pkl",
        )
        parser.add_argument("--min-df", type=int, default=3)
        parser.add_argument("--max-features", type=int, default=50000)
        parser.add_argument(
            "--use-calibrated", action="store_true",
            help="Use CalibratedClassifierCV for probability output",
        )
        parser.add_argument("--pos-thr", type=float, default=0.60)
        parser.add_argument("--neg-thr", type=float, default=0.40)
        parser.add_argument("--test-split", type=float, default=0.15)
        parser.add_argument("--random-state", type=int, default=42)
        parser.add_argument("--max-samples", type=int, default=0)

    def handle(self, *args, **opts):
        if SurveyResponse is None:
            raise CommandError("Cannot import rakerwil.models.SurveyResponse")

        outfile = opts["outfile"]
        min_df = opts["min_df"]
        max_features = opts["max_features"]
        use_calibrated = opts["use_calibrated"]
        pos_thr = opts["pos_thr"]
        neg_thr = opts["neg_thr"]
        test_split = opts["test_split"]
        random_state = opts["random_state"]
        max_samples = opts["max_samples"]

        # --- ambil data dari DB ---
        qs = SurveyResponse.objects.only(
            "one_word", "memorable_moment", "negative_feedback", "sentiment"
        ).all()

        texts: List[str] = []
        labels: List[int] = []  # 1=POS, 0=NEG
        amb_count = 0

        for r in qs.iterator():
            t = " ".join(filter(None, [
                getattr(r, "one_word", None),
                getattr(r, "memorable_moment", None),
                getattr(r, "negative_feedback", None),
            ])).strip()
            if not t:
                continue
            lab = (getattr(r, "sentiment", None) or "").upper()
            if lab == "POS":
                labels.append(1)
                texts.append(t)
            elif lab == "NEG":
                labels.append(0)
                texts.append(t)
            else:
                amb_count += 1

        if not texts:
            raise CommandError("No valid training data found.")
        self.stdout.write(self.style.NOTICE(
            f"Loaded {len(texts)} samples (AMB skipped: {amb_count})"
        ))

        # --- optional subsample ---
        if max_samples > 0 and len(texts) > max_samples:
            from sklearn.utils import resample
            texts, labels = resample(
                texts, labels,
                n_samples=max_samples,
                random_state=random_state,
                replace=False,
            )
            self.stdout.write(self.style.NOTICE(f"Subsampled to {len(texts)} samples."))

        # --- split train/val ---
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            texts, labels,
            test_size=test_split,
            random_state=random_state,
            stratify=labels,
        )

        # --- pipeline ---
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import Pipeline

        vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1, 2),
            min_df=min_df,
            max_features=max_features,
        )
        base_svc = LinearSVC(random_state=random_state)

        if use_calibrated:
            clf = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        else:
            clf = base_svc

        pipe = Pipeline([
            ("tfidf", vectorizer),
            ("clf", clf),
        ])

        self.stdout.write(self.style.NOTICE("Training..."))
        pipe.fit(X_train, y_train)

        # --- evaluasi ---
        from sklearn.metrics import classification_report, accuracy_score, f1_score

        y_pred = pipe.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        self.stdout.write(self.style.SUCCESS(
            f"Validation Accuracy: {acc:.4f} | F1: {f1:.4f}"
        ))
        self.stdout.write(classification_report(y_val, y_pred, target_names=["NEG", "POS"]))

        # --- simpan ---
        import joblib
        meta = {
            "pos_thr": pos_thr,
            "neg_thr": neg_thr,
            "use_calibrated": use_calibrated,
            "min_df": min_df,
            "max_features": max_features,
            "test_split": test_split,
            "random_state": random_state,
        }
        joblib.dump({"pipeline": pipe, "meta": meta}, outfile)
        self.stdout.write(self.style.SUCCESS(f"Model saved to {outfile}"))

        # --- sanity check ---
        samples = [
            "pelayanan bagus cepat dan jelas",
            "sangat mengecewakan, proses ribet dan telat",
            "biasa saja sih"
        ]
        try:
            if use_calibrated:
                proba = pipe.predict_proba(samples)[:, 1]
            else:
                from scipy.special import expit
                df = pipe.decision_function(samples)
                proba = expit(df)
            preds = [
                "POS" if p >= pos_thr else ("NEG" if p <= neg_thr else "AMB")
                for p in proba
            ]
            self.stdout.write(self.style.NOTICE("Sanity-check:"))
            for s, p, lab in zip(samples, proba, preds):
                self.stdout.write(f"- {s} -> p_pos={p:.3f} label={lab}")
        except Exception:
            pass
