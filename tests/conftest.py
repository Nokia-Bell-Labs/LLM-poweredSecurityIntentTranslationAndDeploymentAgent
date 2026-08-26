"""Pytest configuration — set safe defaults before Django loads settings."""

from __future__ import annotations

import os

os.environ.setdefault("DJANGO_DEBUG", "true")
os.environ.setdefault("SECRET_KEY", "pytest-insecure-key")
os.environ.setdefault("START_RATE_LIMIT_PER_MINUTE", "10000")
os.environ.setdefault("APPROVAL_RATE_LIMIT_PER_MINUTE", "10000")
