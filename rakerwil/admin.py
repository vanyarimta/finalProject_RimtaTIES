# rakerwil/admin.py
from django.contrib import admin
from .models import SurveyResponse


@admin.register(SurveyResponse)
class SurveyResponseAdmin(admin.ModelAdmin):
    # hanya kolom yang BENAR-BENAR ada di model saat ini
    list_display = (
        "id",
        "created_at",
        "area",
        "overall_rating",   # alias 'rating' kita tampilkan sebagai overall_rating
        "sentiment",
        "prob_pos",
        "dataset",
        "user",
    )
    list_filter = (
        "area",
        "sentiment",
        "dataset",
        "created_at",
    )
    search_fields = (
        "area",
        "one_word",
        "memorable_moment",
        "negative_feedback",
        "dataset",
    )
    readonly_fields = ("created_at",)
    ordering = ("-created_at", "-id")
