from django.conf import settings
from django.urls import include, path

urlpatterns = [
    path("", include("apps.ui.urls")),
    path("api/", include("apps.intents.urls")),
]

# runserver wires this automatically; ASGI (uvicorn) does not — add explicitly for local dev.
if settings.DEBUG:
    from django.contrib.staticfiles.urls import staticfiles_urlpatterns

    urlpatterns += staticfiles_urlpatterns()
