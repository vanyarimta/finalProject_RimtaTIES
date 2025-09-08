# rakerwil/migrations/0006_add_anonymous_filled_at_safe.py
from django.db import migrations, connection


def add_cols_if_missing(apps, schema_editor):
    """
    Tambahkan kolom 'anonymous' (BOOLEAN DEFAULT 0) dan
    'filled_at' (DATETIME NULL) bila belum ada di SQLite.
    Aman untuk rerun.
    """
    with connection.cursor() as c:
        c.execute("PRAGMA table_info('rakerwil_surveyresponse');")
        cols = {row[1].lower() for row in c.fetchall()}

        if "anonymous" not in cols:
            c.execute("ALTER TABLE rakerwil_surveyresponse ADD COLUMN anonymous BOOLEAN DEFAULT 0;")
            # Set nilai default aman
            c.execute("UPDATE rakerwil_surveyresponse SET anonymous = COALESCE(anonymous, 0)")

        if "filled_at" not in cols:
            c.execute("ALTER TABLE rakerwil_surveyresponse ADD COLUMN filled_at DATETIME;")
            # Isi awal pakai created_at biar nggak null semuanya
            c.execute("UPDATE rakerwil_surveyresponse SET filled_at = COALESCE(filled_at, created_at)")


def noop(apps, schema_editor):
    # backward noop
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('rakerwil', '0005_merge_20250829_0154'),
    ]

    operations = [
        migrations.RunPython(add_cols_if_missing, noop),
    ]
