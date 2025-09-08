# rakerwil/consts.py

# Stopword sederhana; tambahkan sesuai kebutuhan
STOPWORDS_ID = {
    "yang","dan","di","ke","dari","untuk","dengan","atau",
    "itu","ini","ada","saya","kami","kita","karena","pada"
}

# Koordinat kira-kira pusat provinsi (boleh kamu ganti data akurat punyamu)
PROVINCE_COORDS = {
    "ACEH": (5.55, 95.32),
    "SUMATERA UTARA": (3.59, 98.67),
    "SUMATERA BARAT": (-0.95, 100.35),
    "RIAU": (0.51, 101.45),
    "KEPULAUAN RIAU": (0.91, 104.45),
    "JAMBI": (-1.61, 103.61),
    "SUMATERA SELATAN": (-2.99, 104.76),
    "BENGKULU": (-3.80, 102.26),
    "LAMPUNG": (-5.43, 105.27),
    "BANGKA BELITUNG": (-2.13, 106.10),

    "DKI JAKARTA": (-6.20, 106.82),
    "JAWA BARAT": (-6.90, 107.61),
    "JAWA TENGAH": (-7.00, 110.42),
    "DI YOGYAKARTA": (-7.80, 110.36),
    "JAWA TIMUR": (-7.25, 112.75),
    "BANTEN": (-6.12, 106.15),

    "BALI": (-8.65, 115.22),
    "NUSA TENGGARA BARAT": (-8.58, 116.10),
    "NUSA TENGGARA TIMUR": (-10.18, 123.60),

    "KALIMANTAN BARAT": (-0.03, 109.34),
    "KALIMANTAN TENGAH": (-2.21, 113.92),
    "KALIMANTAN SELATAN": (-3.32, 114.59),
    "KALIMANTAN TIMUR": (0.50, 117.14),
    "KALIMANTAN UTARA": (2.72, 117.50),

    "SULAWESI UTARA": (1.49, 124.84),
    "SULAWESI TENGAH": (-0.90, 119.87),
    "SULAWESI SELATAN": (-5.14, 119.41),
    "SULAWESI TENGGARA": (-3.99, 122.52),
    "GORONTALO": (0.54, 123.06),
    "SULAWESI BARAT": (-2.68, 118.89),

    "MALUKU": (-3.70, 128.18),
    "MALUKU UTARA": (0.78, 127.37),
    "PAPUA": (-4.27, 138.96),
    "PAPUA BARAT": (-1.34, 131.00),
    "PAPUA BARAT DAYA": (-0.87, 131.25),
    "PAPUA TENGAH": (-3.81, 137.74),
    "PAPUA PEGUNUNGAN": (-4.18, 138.50),
    "PAPUA SELATAN": (-7.99, 139.38),
}

PROVINCES = list(PROVINCE_COORDS.keys())
