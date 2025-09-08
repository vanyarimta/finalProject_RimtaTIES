from django.db import models
from django.contrib.auth.models import User


class SurveyResponse(models.Model):
    area = models.CharField(max_length=100)
    overall_rating = models.FloatField(null=True, blank=True)
    one_word = models.CharField(max_length=200, null=True, blank=True)
    memorable_moment = models.TextField(null=True, blank=True)
    negative_feedback = models.TextField(null=True, blank=True)

    sentiment = models.CharField(max_length=3, default="AMB")
    prob_pos = models.FloatField(null=True, blank=True)

    # NEW: periode manual dari form
    survey_month = models.PositiveSmallIntegerField(null=True, blank=True)  # 1..12
    survey_year  = models.PositiveSmallIntegerField(null=True, blank=True)  # 2020..2025 (atau bebas)

    created_at = models.DateTimeField(auto_now_add=True)

    user = models.ForeignKey(User, null=True, blank=True, on_delete=models.SET_NULL)
    dataset = models.CharField(max_length=100, default="DEFAULT")




    class Meta:
        ordering = ["-created_at", "-id"]

    # ------------ util ringan agar kompatibel dengan view/template ------------
    @property
    def rating(self):
        return self.overall_rating

    @property
    def filled_at(self):
        # pakai created_at sebagai waktu isian
        return self.created_at

    @property
    def review_text(self):
        # gabungkan semua kolom teks untuk dianalisis/tampil
        parts = [
            self.negative_feedback or "",
            self.memorable_moment or "",
            self.one_word or "",
        ]
        return " ".join([p.strip() for p in parts if p and p.strip()]).strip()
