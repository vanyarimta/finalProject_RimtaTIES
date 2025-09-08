# rakerwil/utils.py
def is_admin(user):
    return bool(getattr(user, "is_authenticated", False)) and (
        getattr(user, "is_staff", False) or getattr(user, "is_superuser", False)
    )

_ALT = {
    "JAKARTA": "DKI JAKARTA",
    "DKI JAKARTA": "DKI JAKARTA",
    "DIY": "DI YOGYAKARTA",
    "D.I. YOGYAKARTA": "DI YOGYAKARTA",
}
def normalize_area(s: str) -> str:
    if not s:
        return ""
    t = s.strip().upper()
    return _ALT.get(t, t)

def _get_dt(obj):
    return getattr(obj, "created_at", None)
