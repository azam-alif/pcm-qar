"""Shared exception hierarchy for the pcm-qar engine."""

from __future__ import annotations


class PcmQarError(Exception):
    """Base class for expected, user-facing engine errors."""
