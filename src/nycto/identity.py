"""Nycto identity helpers: recognizing Nycto's own GitHub comments.

Nycto must distinguish its own past comments from human comments — both to
replay them as assistant turns when reconstructing an issue conversation
(see nycto.agent.build_conversation) and to avoid ever replying to itself.

Two independent signals, combined in :func:`is_nycto_comment`:

1. The hidden feedback marker stamped into every Nycto comment (written by
   ``nycto.triage._feedback_marker``). Authoritative: it survives even when the
   bot login is unknown (the GitHub Actions token often can't resolve a user)
   or changes.
2. The authenticated bot login, for comments that carry no marker (e.g. future
   skip acknowledgements, or comments from older Nycto versions).

This module is intentionally dependency-free and API-agnostic so it survives a
future agent rewrite (e.g. onto LangChain) untouched.
"""
from __future__ import annotations

import re

# Matches the marker written by ``nycto.triage._feedback_marker``. This is the
# single source of truth for the marker format — nycto.feedback imports it.
MARKER_RE = re.compile(r"<!--\s*nycto-feedback\s+trace_id=([0-9a-fA-F-]+)\s*-->")


def parse_trace_id(comment_body: str | None) -> str | None:
    """Extract the Opik trace id from a Nycto comment's hidden marker, or None."""
    if not comment_body:
        return None
    match = MARKER_RE.search(comment_body)
    return match.group(1) if match else None


def has_feedback_marker(comment_body: str | None) -> bool:
    """True if the body carries a Nycto feedback marker (i.e. Nycto wrote it)."""
    return parse_trace_id(comment_body) is not None


def is_nycto_comment(
    author: str | None,
    body: str | None,
    bot_login: str | None,
) -> bool:
    """True if a comment was authored by Nycto.

    Marker presence is authoritative; the login check is a fallback for
    marker-less comments. The login comparison is case-insensitive because
    GitHub logins are case-insensitive.
    """
    if has_feedback_marker(body):
        return True
    if bot_login and author and author.lower() == bot_login.lower():
        return True
    return False
