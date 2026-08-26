from django.urls import path

from . import session_views

urlpatterns = [
    path("intents/start/", session_views.start_intent),
    path("intents/active/", session_views.active_intents),
    path("intents/<str:intent_id>/logs/", session_views.execution_logs),
    path("intents/<str:session_id>/status/", session_views.session_status),
    path("intents/<str:session_id>/clarify/", session_views.session_clarify),
    path("intents/<str:session_id>/approve-irm/", session_views.session_approve_irm),
    path("intents/<str:session_id>/approve-queue/", session_views.session_approve_queue),
    path(
        "intents/<str:session_id>/approve-rollback/",
        session_views.session_approve_rollback,
    ),
    path("intents/<str:intent_id>/audit/", session_views.audit_logs),
    path("intents/<str:intent_id>/", session_views.delete_intent_entry),
    path(
        "intents/<str:intent_id>/confirm-delete/",
        session_views.confirm_delete_intent,
    ),
]
