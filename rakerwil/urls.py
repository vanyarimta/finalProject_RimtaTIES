# rakerwil/urls.py
from django.urls import path
from . import views as v

app_name = "rakerwil"

urlpatterns = [
    # ------- Public -------
    path("", v.form_input, name="form_input"),
    path("form/", v.form_input, name="form_input_alt"),

    # ------- Auth -------
    path("login/", v.login_view, name="login"),
    path("logout/", v.logout_view, name="logout"),

    # ------- Admin -------
    path("adm/", v.admin_dashboard, name="admin_dashboard"),
    path("adm/overview/", v.overview, name="overview"),
    path("adm/explorer/", v.explorer, name="explorer"),

    # ------- Feedback CRUD -------
    path("adm/feedback/<int:pk>/edit/", v.feedback_edit, name="feedback_edit"),
    path("adm/feedback/<int:pk>/delete/", v.feedback_delete, name="feedback_delete"),
]
