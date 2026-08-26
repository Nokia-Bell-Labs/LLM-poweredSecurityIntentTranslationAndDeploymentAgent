from django.utils.decorators import method_decorator
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.generic import TemplateView


@method_decorator(ensure_csrf_cookie, name="dispatch")
class IndexView(TemplateView):
    template_name = "ui/index.html"


@method_decorator(ensure_csrf_cookie, name="dispatch")
class SessionView(TemplateView):
    template_name = "ui/session.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx["session_id"] = self.kwargs["session_id"]
        ctx["api_base"] = "/api"
        return ctx


@method_decorator(ensure_csrf_cookie, name="dispatch")
class ActiveView(TemplateView):
    template_name = "ui/active.html"


@method_decorator(ensure_csrf_cookie, name="dispatch")
class AuditView(TemplateView):
    template_name = "ui/audit.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx["intent_id"] = self.kwargs["intent_id"]
        return ctx
