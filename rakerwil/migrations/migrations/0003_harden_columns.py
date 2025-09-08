from django.db import migrations


SQL_ADD_COLS = [
    # Kolom waktu pengisian
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS filled_at DATETIME;",
    # Kolom teks/form
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS review TEXT;",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS memorable_moment TEXT;",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS one_word VARCHAR(100);",
    # Kolom angka opsional
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS rating REAL;",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS commitment_rating REAL;",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS overall_rating REAL;",
    # Lokasi
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS area VARCHAR(100);",
    # Hasil model
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS sentiment VARCHAR(3) DEFAULT 'POS';",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS prob_pos REAL DEFAULT 0.5;",
    # Identitas responden
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS name VARCHAR(200);",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS npk VARCHAR(50);",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS anonymous BOOLEAN DEFAULT 0;",
    # Timestamp sistem
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS created_at DATETIME;",
    "ALTER TABLE rakerwil_surveyresponse ADD COLUMN IF NOT EXISTS updated_at DATETIME;",
]

SQL_BACKFILL = [
    # Isi default aman agar view tidak error
    "UPDATE rakerwil_surveyresponse SET sentiment = COALESCE(sentiment, 'POS');",
    "UPDATE rakerwil_surveyresponse SET prob_pos = COALESCE(prob_pos, 0.5);",
    "UPDATE rakerwil_surveyresponse SET filled_at = COALESCE(filled_at, created_at);",
]


class Migration(migrations.Migration):

    dependencies = [
        ("rakerwil", "0002_add_sentiment_fields"),  # kalau berbeda, sesuaikan ke migration terakhirmu
    ]

    operations = [
        migrations.RunSQL(sql=";\n".join(SQL_ADD_COLS), reverse_sql=migrations.RunSQL.noop),
        migrations.RunSQL(sql=";\n".join(SQL_BACKFILL), reverse_sql=migrations.RunSQL.noop),
    ]
