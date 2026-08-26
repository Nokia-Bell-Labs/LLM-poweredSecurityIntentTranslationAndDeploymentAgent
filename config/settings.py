import os
import sys
from copy import deepcopy
from pathlib import Path

import logging
from django.core.exceptions import ImproperlyConfigured
from django.utils.log import DEFAULT_LOGGING
from dotenv import load_dotenv

load_dotenv()

if "pytest" in sys.modules:
    os.environ.setdefault("DJANGO_DEBUG", "true")
    os.environ.setdefault("SECRET_KEY", "pytest-insecure-key")

BASE_DIR = Path(__file__).resolve().parent.parent

DEBUG = os.environ.get("DJANGO_DEBUG", "False").lower() in ("1", "true", "yes")

_secret = os.environ.get("SECRET_KEY")
if _secret:
    SECRET_KEY = _secret
else:
    raise ImproperlyConfigured(
        "SECRET_KEY environment variable is required. Copy .env.example to .env and set it."
    )

ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if h.strip()
]
# Django test client / pytest-django use the host "testserver".
if DEBUG and "testserver" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS = [*ALLOWED_HOSTS, "testserver"]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "django.contrib.sessions",
    "rest_framework",
    "corsheaders",
    "apps.intents",
    "apps.core",
    "apps.ui",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
            ],
        },
    },
]

STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_URL = "static/"

# Django requires a default database for internal hooks and pytest-django.
# Application data lives in Neo4j and MongoDB (see source-of-truth.md).
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "django_harness.sqlite3",
    },
}

ASGI_APPLICATION = "config.asgi.application"

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

CORS_ALLOWED_ORIGINS = ["http://localhost:5173"]

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
    "DEFAULT_AUTHENTICATION_CLASSES": [],
}

# LLM provider: ollama | gemini | openai | anthropic
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()

# Ollama (when LLM_PROVIDER=ollama)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:latest")

# Google AI Studio — API key from https://aistudio.google.com/apikey (when LLM_PROVIDER=gemini)
GOOGLE_AI_API_KEY = os.environ.get("GOOGLE_AI_API_KEY", "").strip() or os.environ.get(
    "GEMINI_API_KEY", ""
).strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

# OpenAI (when LLM_PROVIDER=openai)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")

# Anthropic (when LLM_PROVIDER=anthropic)
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620")

TEST_SANDBOX_DIR = BASE_DIR / "test_folder"

# Shared roots for LLM argument validation and filesystem tool execution.
_DEFAULT_PATH_ROOTS = f"/srv,/srv/data,/opt/sandbox,{TEST_SANDBOX_DIR}"

# Comma-separated path prefixes for LLM tool arguments (see sanitize_arguments)
ALLOWED_PATHS = os.environ.get("ALLOWED_PATHS", _DEFAULT_PATH_ROOTS)

# Comma-separated roots for filesystem tool execution (see tools/fs_tools.py)
SANDBOX_ROOT = os.environ.get("SANDBOX_ROOT", _DEFAULT_PATH_ROOTS)


def _bounded_int_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


MAX_JSON_BODY_BYTES = _bounded_int_setting("MAX_JSON_BODY_BYTES", 65536, 1024, 1048576)
MAX_INTENT_CHARS = _bounded_int_setting("MAX_INTENT_CHARS", 8192, 128, 65536)
MAX_USER_ID_CHARS = _bounded_int_setting("MAX_USER_ID_CHARS", 128, 16, 1024)
MAX_LLM_RESPONSE_BYTES = _bounded_int_setting(
    "MAX_LLM_RESPONSE_BYTES", 262144, 4096, 1048576
)
MAX_SUB_INTENTS = _bounded_int_setting("MAX_SUB_INTENTS", 20, 1, 100)
MAX_GENERATED_TASKS = _bounded_int_setting("MAX_GENERATED_TASKS", 50, 1, 500)
MAX_IRM_DEPTH = _bounded_int_setting("MAX_IRM_DEPTH", 3, 1, 10)
MAX_CONCURRENT_PIPELINES = _bounded_int_setting(
    "MAX_CONCURRENT_PIPELINES", 4, 1, 64
)
SESSION_TTL_SECONDS = _bounded_int_setting("SESSION_TTL_SECONDS", 86400, 60, 604800)
START_RATE_LIMIT_PER_MINUTE = _bounded_int_setting(
    "START_RATE_LIMIT_PER_MINUTE", 10, 1, 10000
)
APPROVAL_RATE_LIMIT_PER_MINUTE = _bounded_int_setting(
    "APPROVAL_RATE_LIMIT_PER_MINUTE", 60, 1, 10000
)
ALLOW_PRIVILEGED_PROCESS = os.environ.get(
    "ALLOW_PRIVILEGED_PROCESS", "false"
).strip().lower() in ("1", "true", "yes")

# Enforced by Django before request.body is materialized.
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_JSON_BODY_BYTES

# Neo4j (intent graph)
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "").strip()

# MongoDB (mongoengine — reasoning, interaction, execution logs)
MONGODB_URI = os.environ.get("MONGODB_URI", "").strip()

# ChromaDB HTTP server (see docker-compose / implementation_task.md)
CHROMA_HOST = os.environ.get("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8001"))

SEED_VECTOR_STORE_ON_STARTUP = os.environ.get(
    "SEED_VECTOR_STORE_ON_STARTUP", "false"
).strip().lower() in ("1", "true", "yes")

# When true, apps.intents AppConfig.ready() skips live datastore connections.
# Default on under pytest (conftest may load after django.setup); override with
# SKIP_DATASTORE_INIT=false for integration tests against real services.
_skip_env = os.environ.get("SKIP_DATASTORE_INIT", "").strip().lower()
if _skip_env in ("0", "false", "no"):
    SKIP_DATASTORE_INIT = False
elif _skip_env in ("1", "true", "yes"):
    SKIP_DATASTORE_INIT = True
else:
    SKIP_DATASTORE_INIT = "pytest" in sys.modules


class FlushStreamHandler(logging.StreamHandler):
    """Flush after each record so LLM lines appear immediately under uvicorn/Django."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass


# Ensure `llm` package loggers (outbound request debug lines) reach the server terminal.
LOGGING = deepcopy(DEFAULT_LOGGING)
LOGGING["handlers"]["llm_console"] = {
    "()": "config.settings.FlushStreamHandler",
    "level": "INFO",
}
LOGGING["loggers"]["llm"] = {
    "handlers": ["llm_console"],
    "level": "INFO",
    "propagate": False,
}
