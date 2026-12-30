from django.contrib.auth import views as auth_views
from django.urls import path
from django.views.generic import TemplateView

from . import nhanes, views
from .accounts import signup

urlpatterns = [
    path("", views.index, name="index"),
    path("about/", views.about, name="about"),
    path("history/", views.history, name="history"),
    path("diet-model/", nhanes.page, name="diet_model"),
    path("food/", views.food, name="food"),
    path("scan/", views.scan_report, name="scan"),
    path("lifestyle/", views.lifestyle_page, name="lifestyle"),
    path("login/", auth_views.LoginView.as_view(), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("signup/", signup, name="signup"),
]
