"""Vercel FastAPI entrypoint (framework preset detects `app` here). Config
redirects writable paths to /tmp and durable state to Upstash Redis when
deployed (config.IS_VERCEL)."""

from lacuna.server import app  # noqa: F401
