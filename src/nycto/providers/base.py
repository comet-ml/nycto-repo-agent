"""RepositoryProvider protocol — the seam between Nycto's agent and any backend.

Implementations: GitHubProvider (real GitHub via PyGithub) and GitHubSimulator
(in-memory). Both must satisfy this protocol; the agent only sees the interface.
"""
from __future__ import annotations

from typing import Protocol


class RepositoryProvider(Protocol):
    # ---- identity ----
    # The authenticated bot's GitHub login, or None when it can't be resolved
    # (the GitHub Actions token often can't). Used to recognize Nycto's own
    # comments alongside the feedback marker — see nycto.identity.
    @property
    def bot_login(self) -> str | None: ...

    # ---- read ----
    # get_issue_data returns a dict with keys: number, title, body, state,
    # author, labels, comments. Each comment is a dict with keys: id, author,
    # body, created_at, is_nycto (True when Nycto authored it). Comments are in
    # chronological order.
    def get_issue_data(self, issue_number: int) -> dict: ...
    def search_issues(self, query: str, max_results: int) -> list[dict]: ...
    def list_directory(self, path: str) -> list[str]: ...
    def get_file_contents(self, path: str) -> str: ...
    def fetch_readme(self) -> str | None: ...

    # ---- write ----
    def add_reaction(self, issue_number: int, reaction: str) -> None: ...
    def add_reaction_to_comment(
        self, issue_number: int, comment_id: int, reaction: str
    ) -> None: ...
    def apply_label(self, issue_number: int, label_name: str) -> str: ...
    def post_comment(self, issue_number: int, body: str) -> None: ...
