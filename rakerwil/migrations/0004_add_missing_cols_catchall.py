from django.db import migrations, connection


def add_missing_columns(apps, schema_editor):
    """
    Tambah kolom yang belum ada pada tabel rakerwil_surveyresponse.
    Aman untuk dipanggil berkali-kali: hanya menambah kolom yang belum ada.
    """
    table = "rakerwil_surveyresponse"

    # Cek apakah tabel ada
    with connection.cursor() as cursor:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=%s;", [table])
        row = cursor.fetchone()
        if not row:
            # Tabel belum dibuat (mungkin migration awal belum jalan) — biarkan framework urus.
            return

        # Ambil kolom existing
        cursor.execute(f"PRAGMA table_info('{table}');")
        existing_cols = {r[1].lower() for r in cursor.fetchall()}

        def add(col_sql):
            # col_sql: "ALTER TABLE ... ADD COLUMN <name> <type> DEFAULT ..."
            # Eksekusi hanya jika nama kolom belum ada
            col_name = col_sql.split("ADD COLUMN", 1)[1].strip().split()[0].strip('"').strip("'")
            if col_name.lower() not in existing_cols:
                cursor.execute(col_sql)

        # Identitas
        add(f'ALTER TABLE {table} ADD COLUMN name VARCHAR(200);')
        add(f'ALTER TABLE {table} ADD COLUMN npk VARCHAR(50);')
        add(f'ALTER TABLE {table} ADD COLUMN anonymous BOOLEAN DEFAULT 0;')

        # Lokasi
        add(f'ALTER TABLE {table} ADD COLUMN area VARCHAR(100);')

        # Isi survei
        add(f'ALTER TABLE {table} ADD COLUMN review TEXT;')
        add(f'ALTER TABLE {table} ADD COLUMN memorable_moment TEXT;')
        add(f'ALTER TABLE {table} ADD COLUMN one_word VARCHAR(100);')

        # Skor
        add(f'ALTER TABLE {table} ADD COLUMN rating REAL;')
        add(f'ALTER TABLE {table} ADD COLUMN commitment_rating REAL;')
        add(f'ALTER TABLE {table} ADD COLUMN overall_rating REAL;')

        # Waktu
        add(f'ALTER TABLE {table} ADD COLUMN filled_at DATETIME;')

        # Hasil model
        add(f"ALTER TABLE {table} ADD COLUMN sentiment VARCHAR(3) DEFAULT 'POS';")
        add(f'ALTER TABLE {table} ADD COLUMN prob_pos REAL DEFAULT 0.5;')

        # Timestamps (jaga-jaga)
        add(f'ALTER TABLE {table} ADD COLUMN created_at DATETIME;')
        add(f'ALTER TABLE {table} ADD COLUMN updated_at DATETIME;')

        # Backfill ringan: set default bila NULL (optional, aman dilewati jika kolom baru)
        cursor.execute(f"UPDATE {table} SET anonymous = COALESCE(anonymous, 0);")
        cursor.execute(f"UPDATE {table} SET sentiment = COALESCE(sentiment, 'POS');")
        cursor.execute(f"UPDATE {table} SET prob_pos = COALESCE(prob_pos, 0.5);")
        # Isi filled_at pakai created_at jika kosong
        cursor.execute(f"UPDATE {table} SET filled_at = COALESCE(filled_at, created_at);")


class Migration(migrations.Migration):
    """
    PENTING:
    - Ganti LATEST_DEP di bawah dengan migration terakhir app 'rakerwil' milik Anda.
      Contoh: ('rakerwil', '0002_auto_20250827_1012') atau ('rakerwil', '0001_initial')
    - Ini memastikan urutan eksekusi benar dan tidak error NodeNotFoundError.
    """

    # >>>>>> EDIT BARIS INI SESUAI MIGRATION TERAKHIR KAMU <<<<<<
    dependencies = [
        ('rakerwil', '0004_remove_surveyresponse_dataset_key_and_more'),  # GANTI ke migration terakhir Anda.
    ]

    operations = [
        migrations.RunPython(add_missing_columns, reverse_code=migrations.RunPython.noop),
    ]
