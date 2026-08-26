"""
ASGI config for the filesystem intent system.

Uvicorn entry point:
    uvicorn config.asgi:application --host 0.0.0.0 --port 8000
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

django_application = get_asgi_application()


async def application(scope, receive, send):
    if scope["type"] != "lifespan":
        await django_application(scope, receive, send)
        return

    while True:
        message = await receive()
        if message["type"] == "lifespan.startup":
            from apps.intents.session_views import start_runtime_maintenance

            start_runtime_maintenance()
            await send({"type": "lifespan.startup.complete"})
        elif message["type"] == "lifespan.shutdown":
            from apps.intents.session_views import cancel_background_tasks

            await cancel_background_tasks()
            await send({"type": "lifespan.shutdown.complete"})
            return
