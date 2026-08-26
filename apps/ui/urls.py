from django.urls import path

from . import views

urlpatterns = [
    path("", views.IndexView.as_view(), name="index"),
    path("session/<str:session_id>/", views.SessionView.as_view(), name="session"),
    path("intents/", views.ActiveView.as_view(), name="active"),
    path("intents/<str:intent_id>/audit/", views.AuditView.as_view(), name="audit"),
]
