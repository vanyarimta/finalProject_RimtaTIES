from django.db import migrations, models


def backfill_sentiment(apps, schema_editor):
    SurveyResponse = apps.get_model("rakerwil", "SurveyResponse")
    # Set default values for existing rows that don't have them yet.
    for row in SurveyResponse.objects.all().only("id"):
        # Update with very safe defaults
        SurveyResponse.objects.filter(pk=row.pk).update(
            sentiment="POS",   # neutral default
            prob_pos=0.5
        )


class Migration(migrations.Migration):

    dependencies = [
        ("rakerwil", "0001_initial"),
    ]

    operations = [
        # Add fields if they are missing
        migrations.AddField(
            model_name="surveyresponse",
            name="sentiment",
            field=models.CharField(
                choices=[("POS", "POS"), ("NEG", "NEG")],
                default="POS",
                max_length=3,
            ),
            preserve_default=True,
        ),
        migrations.AddField(
            model_name="surveyresponse",
            name="prob_pos",
            field=models.FloatField(default=0.5),
            preserve_default=True,
        ),
        # If you created the model a long time ago and these fields are also missing,
        # uncomment as needed (otherwise Django will raise "column exists" which is fine to leave commented).
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="review",
        #     field=models.TextField(null=True, blank=True),
        # ),
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="one_word",
        #     field=models.CharField(max_length=100, null=True, blank=True),
        # ),
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="memorable_moment",
        #     field=models.TextField(null=True, blank=True),
        # ),
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="filled_at",
        #     field=models.DateTimeField(null=True, blank=True),
        # ),
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="anonymous",
        #     field=models.BooleanField(default=False),
        # ),
        # migrations.AddField(
        #     model_name="surveyresponse",
        #     name="rating",
        #     field=models.FloatField(null=True, blank=True),
        # ),
        migrations.RunPython(backfill_sentiment, migrations.RunPython.noop),
    ]
