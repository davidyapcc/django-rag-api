"""Django settings. All environment-specific values come from env vars (12-factor)."""

from datetime import timedelta
from pathlib import Path

import environ

BASE_DIR = Path(__file__).resolve().parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    ALLOWED_HOSTS=(list, ["localhost", "127.0.0.1"]),
    CSRF_TRUSTED_ORIGINS=(list, []),
    LLM_PROVIDER=(str, "fake"),
    OPENAI_API_KEY=(str, ""),
    OPENAI_CHAT_MODEL=(str, "gpt-6-luna"),
    OPENAI_EMBEDDING_MODEL=(str, "text-embedding-3-small"),
    # USD per 1M tokens. Check current prices on the provider's pricing page.
    CHAT_INPUT_PRICE_PER_MTOK=(float, 0.10),
    CHAT_OUTPUT_PRICE_PER_MTOK=(float, 0.50),
    EMBEDDING_PRICE_PER_MTOK=(float, 0.02),
    # Who answers when LLM_PROVIDER fails: "" (nobody) or "anthropic" (Claude, ADR 0011).
    LLM_FALLBACK_PROVIDER=(str, ""),
    # Who embeds: "" (LLM_PROVIDER does) or "cloudflare" (Workers AI; chat stays with LLM_PROVIDER).
    EMBEDDING_PROVIDER=(str, ""),
    CLOUDFLARE_ACCOUNT_ID=(str, ""),
    CLOUDFLARE_API_TOKEN=(str, ""),
    CLOUDFLARE_EMBEDDING_MODEL=(str, "@cf/baai/bge-m3"),
    # Relevance cut-off for that model (ADR 0003), measured on the eval corpus (ADR 0010).
    CLOUDFLARE_MAX_DISTANCE=(float, 0.6),
    # WSGI name of the header a trusted edge proxy sets to the client's address, e.g.
    # HTTP_CF_CONNECTING_IP behind Cloudflare. "" when there is none: a client could forge it.
    CLIENT_IP_HEADER=(str, ""),
    # The research agent's tool-calling model: "fake" or "anthropic".
    AGENT_PROVIDER=(str, "fake"),
    AGENT_RUNTIME=(str, "loop"),
    ANTHROPIC_API_KEY=(str, ""),
    ANTHROPIC_MODEL=(str, "claude-haiku-5-5"),
    ANTHROPIC_EFFORT=(str, "medium"),
    # Claude Haiku 5.5 for prompts up to 100k tokens (it costs more beyond that; agent prompts stay
    # far below). Change these with ANTHROPIC_MODEL.
    ANTHROPIC_INPUT_PRICE_PER_MTOK=(float, 0.10),
    ANTHROPIC_OUTPUT_PRICE_PER_MTOK=(float, 0.50),
    AGENT_MAX_STEPS=(int, 6),
    AGENT_MAX_TOOL_CALLS=(int, 12),
    AGENT_MAX_SECONDS=(int, 30),
    AGENT_MAX_OUTPUT_TOKENS=(int, 16000),
    MAX_UPLOAD_BYTES=(int, 2 * 1024 * 1024),
    RAG_TOP_K=(int, 5),
    RAG_MAX_DISTANCE=(float, 0.75),
    RAG_MIN_TEXT_COVERAGE=(float, 0.6),
    # Who reorders retrieved Chunks: "" (nobody), "cloudflare" (Workers AI) or "fake" (offline).
    RERANK_PROVIDER=(str, ""),
    CLOUDFLARE_RERANK_MODEL=(str, "@cf/baai/bge-reranker-base"),
    RERANK_CANDIDATES=(int, 20),
    THROTTLE_ASK=(str, "30/hour"),
    THROTTLE_AGENT=(str, "10/hour"),
    THROTTLE_UPLOAD=(str, "20/day"),
    THROTTLE_GUEST=(str, "20/hour"),
    DEMO_DAILY_BUDGET_USD=(float, 0.50),
    ALLOWANCE_DAILY_USD=(float, 0.10),
    GUEST_ALLOWANCE_DAILY_USD=(float, 0.05),
    GUEST_MAX_DOCUMENTS=(int, 5),
    GUEST_MAX_UPLOAD_BYTES=(int, 500 * 1024),
    TASK_BACKEND=(str, "immediate"),
    QSTASH_URL=(str, "https://qstash.upstash.io"),
    QSTASH_TOKEN=(str, ""),
    QSTASH_CURRENT_SIGNING_KEY=(str, ""),
    QSTASH_NEXT_SIGNING_KEY=(str, ""),
    QSTASH_CALLBACK_BASE_URL=(str, ""),
)
environ.Env.read_env(BASE_DIR / ".env")

SECRET_KEY = env("SECRET_KEY", default="dev-only-insecure-key-do-not-use-in-production-0123456789")
DEBUG = env("DEBUG")
ALLOWED_HOSTS = env("ALLOWED_HOSTS")
CSRF_TRUSTED_ORIGINS = env("CSRF_TRUSTED_ORIGINS")

# Render injects the public hostname; trust it automatically.
if render_host := env("RENDER_EXTERNAL_HOSTNAME", default=""):
    ALLOWED_HOSTS.append(render_host)
    CSRF_TRUSTED_ORIGINS.append(f"https://{render_host}")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.postgres",
    "rest_framework",
    "drf_spectacular",
    "apps.core",
    "apps.accounts",
    "apps.documents",
    "apps.qa",
    "apps.web",
]

CLIENT_IP_HEADER = env("CLIENT_IP_HEADER")

MIDDLEWARE = [
    "apps.core.middleware.ClientIPMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]

DATABASES = {"default": env.db("DATABASE_URL", default="postgres://app:app@localhost:5432/ragapi")}
DATABASES["default"]["CONN_MAX_AGE"] = env.int("CONN_MAX_AGE", default=60)

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedManifestStaticFilesStorage"},
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "rest_framework_simplejwt.authentication.JWTAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.LimitOffsetPagination",
    "PAGE_SIZE": 20,
    "DEFAULT_THROTTLE_CLASSES": ["rest_framework.throttling.ScopedRateThrottle"],
    "DEFAULT_THROTTLE_RATES": {
        "ask": env("THROTTLE_ASK"),
        "agent": env("THROTTLE_AGENT"),
        "upload": env("THROTTLE_UPLOAD"),
        "register": "10/hour",
        "login": "20/hour",
        "guest": env("THROTTLE_GUEST"),
    },
}

SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(minutes=30),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=7),
}

SPECTACULAR_SETTINGS = {
    "TITLE": "Django RAG API",
    "DESCRIPTION": "Upload documents and ask questions answered from them, with citations.",
    "VERSION": "0.1.0",
    "SERVE_INCLUDE_SCHEMA": False,
}

# RAG / LLM
# Matches text-embedding-3-small; changing it needs a migration. A provider whose model is
# smaller pads its vectors to this size (ADR 0010).
EMBEDDING_DIM = 1536
LLM_PROVIDER = env("LLM_PROVIDER")
OPENAI_API_KEY = env("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = env("OPENAI_CHAT_MODEL")
OPENAI_EMBEDDING_MODEL = env("OPENAI_EMBEDDING_MODEL")
CHAT_INPUT_PRICE_PER_MTOK = env("CHAT_INPUT_PRICE_PER_MTOK")
CHAT_OUTPUT_PRICE_PER_MTOK = env("CHAT_OUTPUT_PRICE_PER_MTOK")
EMBEDDING_PRICE_PER_MTOK = env("EMBEDDING_PRICE_PER_MTOK")
LLM_FALLBACK_PROVIDER = env("LLM_FALLBACK_PROVIDER")
EMBEDDING_PROVIDER = env("EMBEDDING_PROVIDER")
CLOUDFLARE_ACCOUNT_ID = env("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = env("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_EMBEDDING_MODEL = env("CLOUDFLARE_EMBEDDING_MODEL")
CLOUDFLARE_MAX_DISTANCE = env("CLOUDFLARE_MAX_DISTANCE")
# Research agent (ADR 0007). Its searches embed with EMBEDDING_PROVIDER, or LLM_PROVIDER if unset.
AGENT_PROVIDER = env("AGENT_PROVIDER")
AGENT_RUNTIME = env("AGENT_RUNTIME")  # loop (hand-written) | langgraph; a request can pick either
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = env("ANTHROPIC_MODEL")
ANTHROPIC_EFFORT = env("ANTHROPIC_EFFORT")
ANTHROPIC_INPUT_PRICE_PER_MTOK = env("ANTHROPIC_INPUT_PRICE_PER_MTOK")
ANTHROPIC_OUTPUT_PRICE_PER_MTOK = env("ANTHROPIC_OUTPUT_PRICE_PER_MTOK")
AGENT_MAX_STEPS = env("AGENT_MAX_STEPS")  # model calls per Agent run
AGENT_MAX_TOOL_CALLS = env("AGENT_MAX_TOOL_CALLS")
AGENT_MAX_SECONDS = env("AGENT_MAX_SECONDS")  # no new model call starts after this long
AGENT_MAX_OUTPUT_TOKENS = env("AGENT_MAX_OUTPUT_TOKENS")  # per model call, thinking included
MAX_UPLOAD_BYTES = env("MAX_UPLOAD_BYTES")
RAG_TOP_K = env("RAG_TOP_K")
RAG_MAX_DISTANCE = env("RAG_MAX_DISTANCE")
# Full-text gate of hybrid retrieval: share of the question's terms a Chunk must contain (ADR 0004).
RAG_MIN_TEXT_COVERAGE = env("RAG_MIN_TEXT_COVERAGE")
# Reranking (ADR 0012): off unless RERANK_PROVIDER is set. The reranker scores the best
# RERANK_CANDIDATES Chunks that passed the gates, and the best top_k by that score are kept.
RERANK_PROVIDER = env("RERANK_PROVIDER")
CLOUDFLARE_RERANK_MODEL = env("CLOUDFLARE_RERANK_MODEL")
RERANK_CANDIDATES = env("RERANK_CANDIDATES")
DEMO_DAILY_BUDGET_USD = env("DEMO_DAILY_BUDGET_USD")  # 0 disables the cap
# Each Owner's share of the Demo budget per UTC day; 0 disables it.
ALLOWANCE_DAILY_USD = env("ALLOWANCE_DAILY_USD")
GUEST_ALLOWANCE_DAILY_USD = env("GUEST_ALLOWANCE_DAILY_USD")
GUEST_MAX_DOCUMENTS = env("GUEST_MAX_DOCUMENTS")
GUEST_MAX_UPLOAD_BYTES = env("GUEST_MAX_UPLOAD_BYTES")

_TASK_BACKENDS = {
    "immediate": "django.tasks.backends.immediate.ImmediateBackend",
    "qstash": "apps.documents.qstash.QStashBackend",
}
TASK_BACKEND = env("TASK_BACKEND")
TASKS = {"default": {"BACKEND": _TASK_BACKENDS[TASK_BACKEND]}}
QSTASH_URL = env("QSTASH_URL")
QSTASH_TOKEN = env("QSTASH_TOKEN")
QSTASH_CURRENT_SIGNING_KEY = env("QSTASH_CURRENT_SIGNING_KEY")
QSTASH_NEXT_SIGNING_KEY = env("QSTASH_NEXT_SIGNING_KEY")
QSTASH_CALLBACK_BASE_URL = env("QSTASH_CALLBACK_BASE_URL") or (
    f"https://{render_host}" if render_host else "http://localhost:8000"
)

LOGIN_URL = "web:login"
LOGIN_REDIRECT_URL = "web:app"
LOGOUT_REDIRECT_URL = "web:landing"

SECURE_REDIRECT_EXEMPT = [r"^api/v1/health/"]  # platform health checks use plain HTTP

if not DEBUG:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_SSL_REDIRECT = env.bool("SECURE_SSL_REDIRECT", default=True)
    SECURE_HSTS_SECONDS = env.int("SECURE_HSTS_SECONDS", default=3600)

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": env("LOG_LEVEL", default="INFO")},
    # The vendor SDKs' HTTP clients log every request URL at INFO, and Cloudflare's carries the
    # account id. Their warnings and errors still come through.
    "loggers": {name: {"level": "WARNING"} for name in ("httpx", "httpx2")},
}
