"""Unit tests for nycto.triage, nycto.agent, and nycto.providers."""
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from github import GithubException

from evals.starter_scenarios import STARTER_SCENARIOS
from nycto import agent
from nycto import triage as nycto
from nycto.providers.github import GitHubProvider
from nycto.providers.scenarios import SCENARIO_BUILDERS, build
from nycto.providers.simulator import GitHubSimulator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _github_exc(status: int, message: str = "error") -> GithubException:
    return GithubException(status, {"message": message}, None)


def _label(name: str) -> MagicMock:
    """A mock GitHub Label. `.name` must be set after construction because
    MagicMock(name=...) sets the mock's repr name, not a `.name` attribute."""
    label = MagicMock()
    label.name = name
    return label


def _make_github_provider() -> GitHubProvider:
    """A GitHubProvider with a mocked PyGithub backend — no constructor I/O."""
    p = GitHubProvider.__new__(GitHubProvider)
    p._gh = MagicMock()
    p._repo = MagicMock()
    p._owner = "test-owner"
    p._name = "test-repo"
    return p


# ---------------------------------------------------------------------------
# _get_repo_owner_name
# ---------------------------------------------------------------------------

class TestGetRepoOwnerName:
    def test_explicit_env_vars(self):
        with patch.dict(os.environ, {
            "NYCTO_GITHUB_REPO_OWNER": "myorg",
            "NYCTO_GITHUB_REPO_NAME": "myrepo",
        }):
            owner, name = nycto._get_repo_owner_name()
        assert owner == "myorg"
        assert name == "myrepo"

    def test_github_repository_fallback(self):
        with patch.dict(os.environ, {
            "NYCTO_GITHUB_REPO_OWNER": "",
            "NYCTO_GITHUB_REPO_NAME": "",
            "GITHUB_REPOSITORY": "fallback-org/fallback-repo",
        }):
            owner, name = nycto._get_repo_owner_name()
        assert owner == "fallback-org"
        assert name == "fallback-repo"

    def test_raises_when_missing(self):
        with patch.dict(os.environ, {
            "NYCTO_GITHUB_REPO_OWNER": "",
            "NYCTO_GITHUB_REPO_NAME": "",
            "GITHUB_REPOSITORY": "",
        }):
            with pytest.raises(ValueError, match="NYCTO_GITHUB_REPO_OWNER"):
                nycto._get_repo_owner_name()


# ---------------------------------------------------------------------------
# _get_issue_number
# ---------------------------------------------------------------------------

class TestGetIssueNumber:
    def test_from_env_var(self):
        with patch.dict(os.environ, {"ISSUE_NUMBER": "99"}):
            assert nycto._get_issue_number() == 99

    def test_from_event_file(self, tmp_path):
        event = {"issue": {"number": 7}}
        event_file = tmp_path / "event.json"
        event_file.write_text(json.dumps(event))
        env = {k: v for k, v in os.environ.items() if k != "ISSUE_NUMBER"}
        env["GITHUB_EVENT_PATH"] = str(event_file)
        with patch.dict(os.environ, env, clear=True):
            assert nycto._get_issue_number() == 7

    def test_empty_env_falls_through_to_event_file(self, tmp_path):
        # Workflows commonly pass `${{ github.event.inputs.foo }}`, which is the
        # empty string on triggers that don't carry that input. Empty must be
        # treated as unset so auto-detection from the event payload still works.
        event = {"issue": {"number": 11}}
        event_file = tmp_path / "event.json"
        event_file.write_text(json.dumps(event))
        with patch.dict(os.environ, {"ISSUE_NUMBER": "", "GITHUB_EVENT_PATH": str(event_file)}, clear=True):
            assert nycto._get_issue_number() == 11

    def test_raises_when_missing(self):
        env = {k: v for k, v in os.environ.items() if k not in ("ISSUE_NUMBER", "GITHUB_EVENT_PATH")}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="ISSUE_NUMBER"):
                nycto._get_issue_number()


# ---------------------------------------------------------------------------
# _load_system_prompt
# ---------------------------------------------------------------------------

class TestLoadSystemPrompt:
    """Nycto always sources its system prompt from Opik as a chat prompt. The
    local base prompt (env override > file > built-in default) only seeds Opik
    on first run, and a legacy text prompt is migrated to a chat prompt."""

    def _call(self, client, **overrides):
        defaults = dict(
            NYCTO_SYSTEM_PROMPT_OVERRIDE="",
            NYCTO_PROMPT_FILE="",
            NYCTO_OPIK_PROMPT_NAME="nycto-system-prompt",
            NYCTO_OPIK_PROMPT_VERSION="",
            REPO_OWNER="test-owner",
            REPO_NAME="test-repo",
            OPIK_PROJECT="nycto:test-owner/test-repo",
            NYCTO_ESCALATION_TAG="Escalated request",
        )
        defaults.update(overrides)
        with patch.multiple("nycto.triage", **defaults):
            with patch("nycto.triage.opik.Opik", return_value=client):
                return nycto.load_system_prompt()

    @staticmethod
    def _chat_prompt(text):
        """A mock ChatPrompt storing the prompt as a single system message."""
        return MagicMock(template=[{"role": "system", "content": text}])

    @classmethod
    def _client(cls, *, get_return=None, get_side_effect=None):
        """A mock Opik client. get_chat_prompt returns a ChatPrompt (or None);
        create_chat_prompt records the messages it was asked to store."""
        c = MagicMock()
        if get_side_effect is not None:
            c.get_chat_prompt.side_effect = get_side_effect
        else:
            c.get_chat_prompt.return_value = get_return
        return c

    @staticmethod
    def _mismatch():
        return nycto.PromptTemplateStructureMismatch(
            "nycto-system-prompt", "text", "chat",
        )

    # --- existing Opik chat prompt is used verbatim ---------------------------

    def test_existing_opik_prompt_used_verbatim(self):
        # The system message content is returned untouched, and no new prompt
        # is created.
        client = self._client(
            get_return=self._chat_prompt("Triage for $repo_owner/$repo_name.")
        )
        result = self._call(client)
        assert result == "Triage for $repo_owner/$repo_name."
        client.create_chat_prompt.assert_not_called()

    def test_get_prompt_scoped_to_project_and_version(self):
        client = self._client(get_return=self._chat_prompt("x"))
        self._call(client, NYCTO_OPIK_PROMPT_VERSION="v3")
        client.get_chat_prompt.assert_called_once_with(
            name="nycto-system-prompt",
            version="v3",
            project_name="nycto:test-owner/test-repo",
        )

    # --- bootstrap: prompt missing -> create chat prompt from local base ------

    def test_creates_from_default_when_missing(self):
        client = self._client(get_return=None)
        result = self._call(client, REPO_OWNER="myorg", REPO_NAME="myrepo")
        # Created from the built-in default with placeholders fully resolved.
        assert "myorg/myrepo" in result
        assert "$repo_owner" not in result
        kwargs = client.create_chat_prompt.call_args.kwargs
        assert kwargs["name"] == "nycto-system-prompt"
        assert kwargs["project_name"] == "nycto:test-owner/test-repo"
        messages = kwargs["messages"]
        assert messages[0]["role"] == "system"
        assert "myorg/myrepo" in messages[0]["content"]

    def test_default_seed_substitutes_escalation_tag(self):
        client = self._client(get_return=None)
        result = self._call(client, NYCTO_ESCALATION_TAG="needs-design")
        assert "needs-design" in result

    def test_default_seed_includes_rating_line(self):
        client = self._client(get_return=None)
        result = self._call(client)
        assert "rate my response" in result

    def test_env_override_seeds_creation_when_missing(self):
        client = self._client(get_return=None)
        result = self._call(
            client,
            NYCTO_SYSTEM_PROMPT_OVERRIDE="Custom prompt for $repo_owner.",
            REPO_OWNER="acme",
        )
        assert result == "Custom prompt for acme."
        messages = client.create_chat_prompt.call_args.kwargs["messages"]
        assert messages == [{"role": "system", "content": "Custom prompt for acme."}]

    def test_file_seeds_creation_when_missing(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("You are a bot for $repo_name.")
        client = self._client(get_return=None)
        result = self._call(client, NYCTO_PROMPT_FILE=str(prompt_file), REPO_NAME="widgets")
        assert result == "You are a bot for widgets."

    def test_env_override_takes_precedence_over_file_as_seed(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("File prompt.")
        client = self._client(get_return=None)
        result = self._call(
            client,
            NYCTO_SYSTEM_PROMPT_OVERRIDE="Env prompt.",
            NYCTO_PROMPT_FILE=str(prompt_file),
        )
        assert result == "Env prompt."

    def test_seed_leaves_unknown_placeholders(self):
        client = self._client(get_return=None)
        result = self._call(
            client,
            NYCTO_SYSTEM_PROMPT_OVERRIDE='Reply with {"key": "value"} for $repo_owner.',
            REPO_OWNER="acme",
        )
        assert '{"key": "value"}' in result
        assert "acme" in result

    # --- migration: legacy text prompt -> chat prompt -------------------------

    def test_migrates_legacy_text_prompt_to_chat(self):
        # get_chat_prompt reports a structure mismatch; the existing text prompt
        # is copied, deleted (by prompt id, not version id), and recreated as a
        # chat prompt.
        client = self._client(get_side_effect=self._mismatch())
        client.rest_client.prompts.retrieve_prompt_version.return_value = MagicMock(
            template="Legacy text body.", prompt_id="prompt-123"
        )
        result = self._call(client)
        assert result == "Legacy text body."
        client.rest_client.prompts.delete_prompt.assert_called_once_with(id="prompt-123")
        kwargs = client.create_chat_prompt.call_args.kwargs
        assert kwargs["name"] == "nycto-system-prompt"
        assert kwargs["project_name"] == "nycto:test-owner/test-repo"
        assert kwargs["messages"] == [{"role": "system", "content": "Legacy text body."}]

    def test_migration_failure_falls_back_to_base(self):
        client = self._client(get_side_effect=self._mismatch())
        client.rest_client.prompts.retrieve_prompt_version.return_value = MagicMock(
            template="Legacy.", prompt_id="prompt-123"
        )
        client.rest_client.prompts.delete_prompt.side_effect = RuntimeError("boom")
        result = self._call(client, REPO_OWNER="myorg", REPO_NAME="myrepo")
        assert "myorg/myrepo" in result
        client.create_chat_prompt.assert_not_called()

    # --- resilience: Opik errors fall back to the local base prompt -----------

    def test_get_prompt_failure_falls_back_to_base(self):
        client = self._client(get_side_effect=RuntimeError("network down"))
        result = self._call(client, REPO_OWNER="myorg", REPO_NAME="myrepo")
        assert "myorg/myrepo" in result
        client.create_chat_prompt.assert_not_called()

    def test_create_failure_falls_back_to_base(self):
        client = self._client(get_return=None)
        client.create_chat_prompt.side_effect = RuntimeError("boom")
        result = self._call(client, REPO_OWNER="myorg", REPO_NAME="myrepo")
        assert "myorg/myrepo" in result


# ---------------------------------------------------------------------------
# GitHubProvider.apply_label
# ---------------------------------------------------------------------------

class TestGitHubProviderApplyLabel:
    def setup_method(self):
        self.provider = _make_github_provider()
        self.mock_issue = MagicMock()
        self.provider._repo.get_issue.return_value = self.mock_issue

    def test_success(self):
        result = self.provider.apply_label(42, "bug")
        self.mock_issue.add_to_labels.assert_called_once_with("bug")
        assert "applied" in result

    def test_creates_label_on_422(self):
        self.mock_issue.add_to_labels.side_effect = [_github_exc(422), None]
        result = self.provider.apply_label(42, "Escalated request")
        self.provider._repo.create_label.assert_called_once_with("Escalated request", "e11d48")
        assert "created and applied" in result

    def test_returns_error_when_create_also_fails(self):
        self.mock_issue.add_to_labels.side_effect = _github_exc(422)
        self.provider._repo.create_label.side_effect = _github_exc(403, "Forbidden")
        result = self.provider.apply_label(42, "Escalated request")
        assert "Error creating label" in result
        assert "Forbidden" in result

    def test_non_422_error_returned_as_message(self):
        self.mock_issue.add_to_labels.side_effect = _github_exc(500, "Server error")
        result = self.provider.apply_label(42, "bug")
        assert "Error applying label" in result
        assert "Server error" in result
        self.provider._repo.create_label.assert_not_called()


# ---------------------------------------------------------------------------
# GitHubProvider.ensure_label
# ---------------------------------------------------------------------------

class TestGitHubProviderEnsureLabel:
    def setup_method(self):
        self.provider = _make_github_provider()

    def test_returns_exists_without_creating(self):
        self.provider._repo.get_labels.return_value = [_label("bug"), _label("Escalated request")]
        result = self.provider.ensure_label("Escalated request")
        assert result == "exists"
        self.provider._repo.create_label.assert_not_called()

    def test_creates_when_missing(self):
        self.provider._repo.get_labels.return_value = [_label("bug")]
        result = self.provider.ensure_label("Escalated request")
        assert result == "created"
        self.provider._repo.create_label.assert_called_once_with("Escalated request", "e11d48")


# ---------------------------------------------------------------------------
# GitHubProvider.get_file_contents
# ---------------------------------------------------------------------------

class TestGitHubProviderGetFileContents:
    def setup_method(self):
        self.provider = _make_github_provider()

    def test_directory_path_returns_error(self):
        self.provider._repo.get_contents.return_value = [MagicMock(), MagicMock()]
        result = self.provider.get_file_contents("src/")
        assert "directory" in result

    def test_file_contents_returned(self):
        mock_content = MagicMock()
        mock_content.decoded_content = b"print('hello')"
        self.provider._repo.get_contents.return_value = mock_content
        result = self.provider.get_file_contents("src/main.py")
        assert result == "print('hello')"

    def test_long_file_truncated(self):
        mock_content = MagicMock()
        mock_content.decoded_content = ("x" * 9000).encode()
        self.provider._repo.get_contents.return_value = mock_content
        result = self.provider.get_file_contents("big.py")
        assert len(result) < 9000
        assert "truncated" in result

    def test_github_exception_returned_as_message(self):
        self.provider._repo.get_contents.side_effect = _github_exc(404, "Not Found")
        result = self.provider.get_file_contents("missing.py")
        assert "Error" in result
        assert "Not Found" in result


# ---------------------------------------------------------------------------
# GitHubProvider — identity, comment enrichment, comment reactions
# ---------------------------------------------------------------------------

class TestGitHubProviderIdentity:
    def setup_method(self):
        self.provider = _make_github_provider()

    def test_bot_login_resolves_and_caches(self):
        self.provider._gh.get_user.return_value = MagicMock(login="nycto[bot]")
        assert self.provider.bot_login == "nycto[bot]"
        # Cached: a second access doesn't re-query the API.
        assert self.provider.bot_login == "nycto[bot]"
        self.provider._gh.get_user.assert_called_once()

    def test_bot_login_none_when_unresolvable(self):
        # The GitHub Actions token frequently can't resolve a user.
        self.provider._gh.get_user.side_effect = _github_exc(403, "Forbidden")
        assert self.provider.bot_login is None

    def test_add_reaction_to_comment(self):
        mock_issue = MagicMock()
        mock_comment = MagicMock()
        self.provider._repo.get_issue.return_value = mock_issue
        mock_issue.get_comment.return_value = mock_comment
        self.provider.add_reaction_to_comment(7, 456, "eyes")
        self.provider._repo.get_issue.assert_called_once_with(7)
        mock_issue.get_comment.assert_called_once_with(456)
        mock_comment.create_reaction.assert_called_once_with("eyes")


class TestGitHubProviderGetIssueData:
    def _comment(self, *, id, login, body, created="2020-01-01T00:00:00+00:00"):
        from datetime import datetime
        c = MagicMock()
        c.id = id
        c.user = MagicMock()
        c.user.login = login
        c.body = body
        c.created_at = datetime.fromisoformat(created)
        return c

    def _provider_with(self, issue):
        provider = _make_github_provider()
        provider._repo.get_issue.return_value = issue
        provider._gh.get_user.return_value = MagicMock(login="nycto-bot")
        return provider

    def _issue(self, comments):
        issue = MagicMock()
        issue.number = 5
        issue.title = "Title"
        issue.body = "Body"
        issue.state = "open"
        issue.user = MagicMock()
        issue.user.login = "reporter"
        issue.labels = [_label("bug")]
        issue.get_comments.return_value = comments
        return issue

    def test_comments_carry_id_author_timestamp_and_is_nycto(self):
        comments = [
            self._comment(id=1, login="alice", body="me too"),
            self._comment(id=2, login="nycto-bot", body="my triage"),
        ]
        provider = self._provider_with(self._issue(comments))
        data = provider.get_issue_data(5)
        c0, c1 = data["comments"]
        assert c0 == {
            "id": 1, "author": "alice", "body": "me too",
            "created_at": "2020-01-01T00:00:00+00:00", "is_nycto": False,
        }
        assert c1["is_nycto"] is True  # author matches bot_login

    def test_marker_comment_is_nycto_even_from_other_author(self):
        comments = [self._comment(
            id=9, login="random-user",
            body="reply\n<!-- nycto-feedback trace_id=abc-123 -->",
        )]
        provider = self._provider_with(self._issue(comments))
        assert provider.get_issue_data(5)["comments"][0]["is_nycto"] is True

    def test_only_most_recent_comments_kept(self):
        from nycto.providers import github as gh_mod
        comments = [self._comment(id=i, login="u", body=f"c{i}") for i in range(60)]
        provider = self._provider_with(self._issue(comments))
        kept = provider.get_issue_data(5)["comments"]
        assert len(kept) == gh_mod._MAX_COMMENTS
        # The tail (most recent) is retained.
        assert kept[-1]["id"] == 59


# ---------------------------------------------------------------------------
# build_repo_context  (moved to agent.py)
# ---------------------------------------------------------------------------

class TestBuildRepoContext:
    def test_contains_repo_tree(self):
        result = agent.build_repo_context(["src/", "README.md"], None)
        assert "src/" in result
        assert "README.md" in result

    def test_contains_readme(self):
        result = agent.build_repo_context(None, "This project does X.")
        assert "This project does X." in result

    def test_contains_both(self):
        result = agent.build_repo_context(["src/"], "My README.")
        assert "src/" in result
        assert "My README." in result

    def test_empty_when_both_none(self):
        result = agent.build_repo_context(None, None)
        assert result == ""


# ---------------------------------------------------------------------------
# build_issue_message  (moved to agent.py)
# ---------------------------------------------------------------------------

class TestBuildIssueMessage:
    def _issue(self, **overrides):
        base = {
            "number": 1,
            "title": "Something broke",
            "author": "user1",
            "labels": [],
            "state": "open",
            "body": "It does not work.",
            "comments": [],
        }
        base.update(overrides)
        return base

    def test_contains_title_and_body(self):
        msg = agent.build_issue_message(self._issue())
        assert "Something broke" in msg
        assert "It does not work." in msg

    def test_contains_comments(self):
        issue = self._issue(comments=[{"author": "alice", "body": "Me too!"}])
        msg = agent.build_issue_message(issue)
        assert "alice" in msg
        assert "Me too!" in msg

    def test_does_not_contain_repo_tree_or_readme(self):
        msg = agent.build_issue_message(self._issue())
        assert "Repository root" not in msg
        assert "Repository README" not in msg

    def test_labels_shown(self):
        msg = agent.build_issue_message(self._issue(labels=["bug", "help wanted"]))
        assert "bug" in msg
        assert "help wanted" in msg

    def test_no_labels_shows_none(self):
        msg = agent.build_issue_message(self._issue(labels=[]))
        assert "none" in msg


# ---------------------------------------------------------------------------
# strip_nycto_footer
# ---------------------------------------------------------------------------

class TestStripNyctoFooter:
    def test_removes_feedback_marker(self):
        body = "My triage answer.\n\n<!-- nycto-feedback trace_id=abc-123 -->"
        assert agent.strip_nycto_footer(body) == "My triage answer."

    def test_removes_rating_line(self):
        body = "Answer.\n\n_Was this helpful? React to this comment with 👍 or 👎 to rate my response._"
        assert agent.strip_nycto_footer(body) == "Answer."

    def test_removes_opik_trace_link_and_separator(self):
        body = (
            "Answer.\n\n---\n*[View Nycto trace in Opik](https://example.com/x)*"
            "\n\n<!-- nycto-feedback trace_id=abc-123 -->"
        )
        assert agent.strip_nycto_footer(body) == "Answer."

    def test_preserves_body_without_footer(self):
        assert agent.strip_nycto_footer("Just an answer.") == "Just an answer."

    def test_keeps_internal_horizontal_rules(self):
        # Only trailing separators are dropped; mid-body structure survives.
        body = "## Solution\nDo X.\n\n---\n\n## Next Steps\nDo Y."
        assert agent.strip_nycto_footer(body) == body


# ---------------------------------------------------------------------------
# build_conversation
# ---------------------------------------------------------------------------

class TestBuildConversation:
    def _issue(self, comments, **overrides):
        base = {
            "number": 1,
            "title": "Something broke",
            "author": "user1",
            "labels": [],
            "state": "open",
            "body": "It does not work.",
            "comments": comments,
        }
        base.update(overrides)
        return base

    def _comment(self, author, body, is_nycto):
        return {"id": 1, "author": author, "body": body,
                "created_at": "2020-01-01T00:00:01+00:00", "is_nycto": is_nycto}

    def test_issue_only_is_single_user_turn(self):
        msgs = agent.build_conversation(self._issue([]), bot_login="nycto-bot")
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        assert "Something broke" in msgs[0]["content"]
        assert "It does not work." in msgs[0]["content"]

    def test_nycto_comment_becomes_assistant_turn(self):
        comments = [self._comment("nycto-bot", "Here is my triage.", True)]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[1]["content"] == "Here is my triage."

    def test_human_followup_becomes_user_turn_with_attribution(self):
        comments = [
            self._comment("nycto-bot", "My triage.", True),
            self._comment("alice", "That didn't work.", False),
        ]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
        assert "**@alice**: That didn't work." == msgs[2]["content"]

    def test_consecutive_same_role_comments_coalesced(self):
        comments = [
            self._comment("alice", "first", False),
            self._comment("bob", "second", False),
        ]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        # Issue turn + the two human comments all coalesce into one user turn.
        assert [m["role"] for m in msgs] == ["user"]
        assert "**@alice**: first" in msgs[0]["content"]
        assert "**@bob**: second" in msgs[0]["content"]

    def test_alternation_preserved_across_back_and_forth(self):
        comments = [
            self._comment("alice", "q1", False),
            self._comment("nycto-bot", "a1", True),
            self._comment("alice", "q2", False),
            self._comment("nycto-bot", "a2", True),
        ]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]

    def test_strips_footer_from_replayed_nycto_turn(self):
        body = "Triage.\n\n_Was this helpful? React with 👍 or 👎._\n\n<!-- nycto-feedback trace_id=abc-123 -->"
        comments = [self._comment("nycto-bot", body, True)]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        assert msgs[1]["content"] == "Triage."

    def test_falls_back_to_login_when_is_nycto_absent(self):
        # Comments lacking the precomputed is_nycto flag are classified live.
        comments = [{"author": "nycto-bot", "body": "mine"}]
        msgs = agent.build_conversation(self._issue(comments), bot_login="nycto-bot")
        assert msgs[1]["role"] == "assistant"


# ---------------------------------------------------------------------------
# GitHubSimulator
# ---------------------------------------------------------------------------

class TestGitHubSimulator:
    def test_get_issue_data_returns_added_issue(self):
        sim = GitHubSimulator().add_issue(7, title="bug", body="broken")
        data = sim.get_issue_data(7)
        assert data["number"] == 7
        assert data["title"] == "bug"
        assert data["body"] == "broken"
        assert data["labels"] == []
        assert data["state"] == "open"

    def test_get_issue_data_is_a_copy(self):
        # Callers shouldn't be able to mutate simulator state via the dict.
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.get_issue_data(7)["labels"].append("hacked")
        assert sim.issue(7)["labels"] == []

    def test_default_search_substring_match(self):
        sim = (
            GitHubSimulator()
            .add_issue(1, title="multi-gpu hang", body="all-reduce deadlock")
            .add_issue(2, title="docs typo", body="fix readme")
            .add_issue(3, title="cli flag parsing", body="multi-arg bug")
        )
        results = sim.search_issues("multi", 10)
        nums = {r["number"] for r in results}
        assert nums == {1, 3}

    def test_default_search_requires_all_tokens(self):
        sim = (
            GitHubSimulator()
            .add_issue(1, title="multi-gpu hang", body="all-reduce deadlock")
            .add_issue(2, title="single-gpu hang", body="something else")
        )
        results = sim.search_issues("multi gpu", 10)
        assert {r["number"] for r in results} == {1}

    def test_search_max_results_respected(self):
        sim = GitHubSimulator()
        for n in range(1, 6):
            sim.add_issue(n, title="hang", body="bug")
        results = sim.search_issues("hang", max_results=3)
        assert len(results) == 3

    def test_search_handler_swap(self):
        sim = GitHubSimulator().add_issue(1, title="t", body="b")
        sim.set_search_handler(lambda q, n, issues: [{"sentinel": True}])
        assert sim.search_issues("anything", 10) == [{"sentinel": True}]

    def test_list_directory_root(self):
        sim = (
            GitHubSimulator()
            .add_file("README.md", "x")
            .add_file("src/a.py", "x")
            .add_file("src/b.py", "x")
            .add_file("tests/t.py", "x")
        )
        entries = sim.list_directory("")
        assert "src/" in entries
        assert "tests/" in entries
        assert "README.md" in entries

    def test_list_directory_subpath(self):
        sim = (
            GitHubSimulator()
            .add_file("src/a.py", "x")
            .add_file("src/nested/b.py", "x")
        )
        entries = sim.list_directory("src")
        assert "a.py" in entries
        assert "nested/" in entries

    def test_get_file_contents_hit_and_miss(self):
        sim = GitHubSimulator().add_file("a.py", "print('hi')")
        assert sim.get_file_contents("a.py") == "print('hi')"
        assert "Not Found" in sim.get_file_contents("missing.py")

    def test_get_file_contents_truncates(self):
        sim = GitHubSimulator().add_file("big.py", "x" * 9000)
        result = sim.get_file_contents("big.py")
        assert "truncated" in result
        assert len(result) < 9000

    def test_apply_label_mutates_state(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.apply_label(7, "Escalated request")
        assert "Escalated request" in sim.issue(7)["labels"]
        assert ("apply_label", 7, "Escalated request") in sim.calls

    def test_apply_label_dedupes(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b", labels=["bug"])
        sim.apply_label(7, "bug")
        assert sim.issue(7)["labels"] == ["bug"]

    def test_apply_label_unknown_issue_returns_error(self):
        sim = GitHubSimulator()
        result = sim.apply_label(999, "bug")
        assert "Error" in result

    def test_post_comment_records_and_appends(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.post_comment(7, "hello")
        comments = sim.issue(7)["comments"]
        assert len(comments) == 1
        posted = comments[0]
        assert posted["author"] == "nycto-bot"
        assert posted["body"] == "hello"
        # Comments posted by the bot are recognized as Nycto's own.
        assert posted["is_nycto"] is True
        assert "id" in posted and "created_at" in posted
        assert ("post_comment", 7, "hello") in sim.calls

    def test_add_comment_from_human_is_not_nycto(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.add_comment(7, author="alice", body="still broken")
        comment = sim.issue(7)["comments"][-1]
        assert comment["author"] == "alice"
        assert comment["is_nycto"] is False

    def test_comment_with_marker_recognized_as_nycto(self):
        # Even from a non-bot author, a feedback marker marks it as Nycto's.
        sim = GitHubSimulator().add_issue(
            7, title="t", body="b",
            comments=[{"author": "someone-else",
                       "body": "reply\n<!-- nycto-feedback trace_id=abc-123 -->"}],
        )
        assert sim.issue(7)["comments"][0]["is_nycto"] is True

    def test_comment_ids_and_timestamps_are_monotonic(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.add_comment(7, author="alice", body="one")
        sim.add_comment(7, author="bob", body="two")
        c1, c2 = sim.issue(7)["comments"]
        assert c1["id"] < c2["id"]
        assert c1["created_at"] < c2["created_at"]

    def test_add_reaction_to_comment_records(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.add_reaction_to_comment(7, 123, "eyes")
        assert ("add_reaction_to_comment", 7, 123, "eyes") in sim.calls

    def test_bot_login_default(self):
        assert GitHubSimulator().bot_login == "nycto-bot"
        assert GitHubSimulator(bot_login="custom-bot").bot_login == "custom-bot"

    def test_add_reaction_records_only(self):
        sim = GitHubSimulator().add_issue(7, title="t", body="b")
        sim.add_reaction(7, "eyes")
        assert ("add_reaction", 7, "eyes") in sim.calls

    def test_fetch_readme(self):
        sim = GitHubSimulator()
        assert sim.fetch_readme() is None
        sim.set_readme("# Repo")
        assert sim.fetch_readme() == "# Repo"


class TestGitHubSimulatorUpstream:
    """When constructed with an upstream provider, file-side reads delegate."""

    def _upstream(self) -> MagicMock:
        up = MagicMock()
        up.get_file_contents.return_value = "real-file-body"
        up.list_directory.return_value = ["src/", "README.md"]
        up.fetch_readme.return_value = "# real readme"
        return up

    def test_get_file_contents_delegates(self):
        up = self._upstream()
        sim = GitHubSimulator(upstream=up)
        assert sim.get_file_contents("any/path.py") == "real-file-body"
        up.get_file_contents.assert_called_once_with("any/path.py")

    def test_list_directory_delegates(self):
        up = self._upstream()
        sim = GitHubSimulator(upstream=up)
        assert sim.list_directory("src") == ["src/", "README.md"]
        up.list_directory.assert_called_once_with("src")

    def test_fetch_readme_delegates(self):
        up = self._upstream()
        sim = GitHubSimulator(upstream=up)
        assert sim.fetch_readme() == "# real readme"
        up.fetch_readme.assert_called_once_with()

    def test_upstream_shadows_local_files(self):
        # When upstream is set, local files (if any) are ignored — delegation
        # is total, not a fallback. Scenarios.py prevents mixing, but the
        # simulator's own behavior should be unambiguous.
        up = self._upstream()
        sim = GitHubSimulator(upstream=up).add_file("local.py", "local-body")
        assert sim.get_file_contents("local.py") == "real-file-body"

    def test_issue_reads_remain_simulated(self):
        up = self._upstream()
        sim = GitHubSimulator(upstream=up).add_issue(1, title="t", body="b")
        # Upstream is never consulted for issues.
        assert sim.get_issue_data(1)["title"] == "t"
        up.get_issue_data.assert_not_called()

    def test_writes_remain_simulated(self):
        up = self._upstream()
        sim = GitHubSimulator(upstream=up).add_issue(1, title="t", body="b")
        sim.apply_label(1, "bug")
        sim.post_comment(1, "hi")
        # Mutations land on the simulator; upstream is untouched.
        assert "bug" in sim.issue(1)["labels"]
        up.apply_label.assert_not_called()
        up.post_comment.assert_not_called()


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------

class TestScenarioBuilders:
    def test_default_builder_populates_simulator(self):
        spec = {
            "owner": "acme",
            "name": "widgets",
            "readme": "hello",
            "files": {"src/a.py": "code"},
            "issues": [
                {"number": 1, "title": "t", "body": "b"},
                {"number": 2, "title": "u", "body": "c"},
            ],
        }
        sim = build("default", spec)
        assert sim.owner == "acme"
        assert sim.name == "widgets"
        assert sim.fetch_readme() == "hello"
        assert sim.get_file_contents("src/a.py") == "code"
        assert sim.get_issue_data(1)["title"] == "t"
        assert sim.get_issue_data(2)["title"] == "u"

    def test_unknown_scenario_raises(self):
        with pytest.raises(ValueError, match="Unknown scenario"):
            build("does-not-exist", {})

    def test_search_rate_limited_drops_after_two_calls(self):
        # "files": {} keeps the spec in simulated mode; we're only exercising
        # search behavior here, not file reads.
        spec = {
            "files": {},
            "issues": [{"number": 1, "title": "hang", "body": "deadlock"}],
        }
        sim = build("search-rate-limited", spec)
        # First two calls hit the underlying default search
        assert sim.search_issues("hang", 10) != []
        assert sim.search_issues("hang", 10) != []
        # Third+ return empty
        assert sim.search_issues("hang", 10) == []
        assert sim.search_issues("hang", 10) == []

    def test_default_builder_registered(self):
        assert "default" in SCENARIO_BUILDERS

    def test_real_mode_builds_upstream_when_files_absent(self, monkeypatch):
        # No "files" key → real-GitHub mode. _default constructs a
        # GitHubProvider with the spec's owner/name and the env token,
        # and passes it to the simulator as upstream.
        captured: dict = {}
        fake_upstream = MagicMock()

        def fake_provider_ctor(token, owner, name):
            captured["args"] = (token, owner, name)
            return fake_upstream

        monkeypatch.setenv("GITHUB_TOKEN", "ghp_real_token")
        monkeypatch.setattr("nycto.providers.scenarios.GitHubProvider", fake_provider_ctor)

        spec = {"owner": "acme", "name": "widgets", "issues": [
            {"number": 1, "title": "t", "body": "b"},
        ]}
        sim = build("default", spec)

        assert captured["args"] == ("ghp_real_token", "acme", "widgets")
        # File-side reads now hit the upstream mock.
        fake_upstream.fetch_readme.return_value = "real readme"
        assert sim.fetch_readme() == "real readme"
        # Issues stayed simulated.
        assert sim.get_issue_data(1)["title"] == "t"

    def test_real_mode_raises_when_token_missing(self, monkeypatch):
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        with pytest.raises(ValueError, match="GITHUB_TOKEN"):
            build("default", {"owner": "acme", "name": "widgets"})

    def test_real_mode_raises_when_token_is_unused_sentinel(self, monkeypatch):
        # GITHUB_TOKEN=unused is the eval-time placeholder; real-mode scenarios
        # need an actual token.
        monkeypatch.setenv("GITHUB_TOKEN", "unused")
        with pytest.raises(ValueError, match="GITHUB_TOKEN"):
            build("default", {"owner": "acme", "name": "widgets"})

    def test_real_mode_rejects_readme_key(self, monkeypatch):
        # In real mode the README comes from GitHub — a stray "readme" key
        # would be silently shadowed, so we reject it loudly.
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_real_token")
        monkeypatch.setattr("nycto.providers.scenarios.GitHubProvider", MagicMock())
        with pytest.raises(ValueError, match="readme"):
            build("default", {"owner": "acme", "name": "w", "readme": "x"})

    def test_simulated_mode_does_not_build_upstream(self, monkeypatch):
        # Even if GITHUB_TOKEN is set, presence of "files" keeps it offline.
        ctor = MagicMock()
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_real_token")
        monkeypatch.setattr("nycto.providers.scenarios.GitHubProvider", ctor)
        build("default", {"files": {"a.py": "x"}, "issues": []})
        ctor.assert_not_called()


# ---------------------------------------------------------------------------
# make_tools
# ---------------------------------------------------------------------------

class TestMakeTools:
    def setup_method(self):
        self.sim = (
            GitHubSimulator()
            .add_issue(42, title="t", body="b")
            .add_file("src/a.py", "code")
            .add_issue(7, title="hang", body="multi-gpu deadlock")
        )
        self.tools = agent.make_tools(self.sim, issue_number=42)

    def test_search_issues_returns_json_string(self):
        result = self.tools["search_issues"]("hang", 10)
        parsed = json.loads(result)
        assert isinstance(parsed, list)
        assert parsed[0]["number"] == 7

    def test_list_directory_returns_json_string(self):
        result = self.tools["list_directory"]("")
        parsed = json.loads(result)
        assert "src/" in parsed

    def test_get_file_contents_returns_string(self):
        assert self.tools["get_file_contents"]("src/a.py") == "code"

    def test_get_file_contents_blocks_path_traversal(self):
        result = self.tools["get_file_contents"]("../../etc/passwd")
        assert "not allowed" in result

    def test_apply_label_uses_bound_issue_number(self):
        # The tool dispatch only passes label_name; issue number was bound at
        # make_tools() time.
        self.tools["apply_label"]("Escalated request")
        assert "Escalated request" in self.sim.issue(42)["labels"]


# ---------------------------------------------------------------------------
# make_tool_definitions
# ---------------------------------------------------------------------------

class TestMakeToolDefinitions:
    def test_includes_skip_response_with_required_reason(self):
        defs = {d["name"]: d for d in agent.make_tool_definitions("Escalated request")}
        assert "skip_response" in defs
        assert defs["skip_response"]["input_schema"]["required"] == ["reason"]

    def test_escalation_tag_threaded_into_apply_label(self):
        defs = {d["name"]: d for d in agent.make_tool_definitions("needs-design")}
        assert "needs-design" in defs["apply_label"]["description"]


# ---------------------------------------------------------------------------
# run_agent — the tool-calling loop, conversation seeding, and skip path
# ---------------------------------------------------------------------------

class _FakeClient:
    """Anthropic stand-in: returns scripted responses and records create() calls."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    @property
    def messages(self):
        return self

    def create(self, **kwargs):
        # Snapshot the messages list: run_agent mutates the same list object
        # after create() returns, so a stored reference would reflect later state.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


def _text_block(text):
    return SimpleNamespace(type="text", text=text)


def _tool_block(name, tool_input, id="tool-1"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=id)


def _response(stop_reason, content):
    return SimpleNamespace(stop_reason=stop_reason, content=content)


def _run(sim, client, issue_number=1):
    return agent.run_agent(
        sim, issue_number, client=client, system_prompt="sys",
        escalation_tag="Escalated request", repo_owner="o", repo_name="r",
    )


class TestRunAgent:
    def _sim(self):
        return GitHubSimulator().add_issue(1, title="t", body="b").set_readme("# repo")

    def test_returns_text_on_end_turn(self):
        client = _FakeClient([_response("end_turn", [_text_block("My answer.")])])
        text, _ = _run(self._sim(), client)
        assert text == "My answer."

    def test_skip_response_returns_none(self):
        client = _FakeClient([
            _response("tool_use", [_tool_block("skip_response", {"reason": "already answered"})]),
        ])
        text, _ = _run(self._sim(), client)
        assert text is None

    def test_dispatches_tool_then_finishes(self):
        client = _FakeClient([
            _response("tool_use", [_tool_block("list_directory", {"path": ""})]),
            _response("end_turn", [_text_block("done")]),
        ])
        text, _ = _run(self._sim(), client)
        assert text == "done"
        # The second turn carries the tool_result back to the model.
        second = client.calls[1]["messages"]
        tool_results = [
            block
            for m in second
            if isinstance(m["content"], list)
            for block in m["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"
        ]
        assert tool_results

    def test_seeds_conversation_with_prior_nycto_turn(self):
        sim = self._sim()
        sim.add_comment(1, author="nycto-bot", body="prior triage")
        sim.add_comment(1, author="alice", body="that didn't work")
        client = _FakeClient([_response("end_turn", [_text_block("reply")])])
        _run(sim, client)
        sent = client.calls[0]["messages"]
        # Nycto's earlier comment is replayed as an assistant turn.
        assert any(m["role"] == "assistant" and "prior triage" in m["content"] for m in sent)
        # The final turn is a user turn with the action nudge folded in.
        assert sent[-1]["role"] == "user"
        assert "skip_response" in sent[-1]["content"]


# ---------------------------------------------------------------------------
# _get_triggering_comment
# ---------------------------------------------------------------------------

class TestGetTriggeringComment:
    def test_parses_comment_from_event(self, tmp_path):
        event = {"issue": {"number": 5},
                 "comment": {"id": 99, "user": {"login": "alice"}, "body": "help please"}}
        event_file = tmp_path / "event.json"
        event_file.write_text(json.dumps(event))
        with patch.dict(os.environ, {"GITHUB_EVENT_PATH": str(event_file)}):
            comment = nycto._get_triggering_comment()
        assert comment == {"id": 99, "author": "alice", "body": "help please"}

    def test_none_when_event_has_no_comment(self, tmp_path):
        event_file = tmp_path / "event.json"
        event_file.write_text(json.dumps({"issue": {"number": 5}}))
        with patch.dict(os.environ, {"GITHUB_EVENT_PATH": str(event_file)}):
            assert nycto._get_triggering_comment() is None

    def test_none_when_no_event_path(self):
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_EVENT_PATH"}
        with patch.dict(os.environ, env, clear=True):
            assert nycto._get_triggering_comment() is None


# ---------------------------------------------------------------------------
# triage.main — loop guard, reaction target, skip handling
# ---------------------------------------------------------------------------

class TestMain:
    def _event(self, tmp_path, monkeypatch, event):
        event_file = tmp_path / "event.json"
        event_file.write_text(json.dumps(event))
        monkeypatch.setenv("ISSUE_NUMBER", str(event["issue"]["number"]))
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))

    def _provider(self):
        provider = MagicMock()
        provider.bot_login = "nycto-bot"
        provider.get_issue_data.return_value = {"title": "t"}
        return provider

    def _patches(self, provider, *, agent_return):
        return (
            patch("nycto.triage.GitHubProvider", return_value=provider),
            patch("nycto.triage.run_agent", return_value=agent_return),
            patch("nycto.triage.load_system_prompt", return_value="sys"),
            patch("nycto.triage.make_client", return_value=MagicMock()),
        )

    def _run_main(self, provider, agent_return):
        p1, p2, p3, p4 = self._patches(provider, agent_return=agent_return)
        with p1, p2 as run_agent_mock, p3, p4:
            nycto.main()
        return run_agent_mock

    def test_skips_own_triggering_comment(self, tmp_path, monkeypatch):
        # A comment carrying Nycto's feedback marker must never trigger a run.
        self._event(tmp_path, monkeypatch, {
            "issue": {"number": 5},
            "comment": {"id": 1, "user": {"login": "someone"},
                        "body": "reply\n<!-- nycto-feedback trace_id=abc-123 -->"},
        })
        provider = self._provider()
        run_agent_mock = self._run_main(provider, ("text", None))
        run_agent_mock.assert_not_called()
        provider.add_reaction.assert_not_called()
        provider.add_reaction_to_comment.assert_not_called()

    def test_reacts_on_triggering_comment(self, tmp_path, monkeypatch):
        self._event(tmp_path, monkeypatch, {
            "issue": {"number": 5},
            "comment": {"id": 99, "user": {"login": "alice"}, "body": "help"},
        })
        provider = self._provider()
        self._run_main(provider, (None, None))  # skip keeps the path short
        provider.add_reaction_to_comment.assert_called_once_with(5, 99, "eyes")
        provider.add_reaction.assert_not_called()

    def test_reacts_on_issue_when_no_comment(self, tmp_path, monkeypatch):
        self._event(tmp_path, monkeypatch, {"issue": {"number": 5}})
        provider = self._provider()
        self._run_main(provider, (None, None))
        provider.add_reaction.assert_called_once_with(5, "eyes")
        provider.add_reaction_to_comment.assert_not_called()

    def test_does_not_post_when_skipped(self, tmp_path, monkeypatch):
        self._event(tmp_path, monkeypatch, {"issue": {"number": 5}})
        provider = self._provider()
        self._run_main(provider, (None, "trace-1"))
        provider.post_comment.assert_not_called()

    def test_posts_comment_on_normal_response(self, tmp_path, monkeypatch):
        self._event(tmp_path, monkeypatch, {"issue": {"number": 5}})
        provider = self._provider()
        self._run_main(provider, ("Here is my triage.", None))
        provider.post_comment.assert_called_once()
        posted_body = provider.post_comment.call_args.args[1]
        assert "Here is my triage." in posted_body


# ---------------------------------------------------------------------------
# Starter scenarios — each must build cleanly and have a triagable target
# ---------------------------------------------------------------------------

class TestStarterScenarios:
    @pytest.mark.parametrize("item", STARTER_SCENARIOS, ids=lambda i: i["description"])
    def test_scenario_has_required_keys(self, item):
        assert "description" in item
        assert "data" in item
        assert "assertions" in item and isinstance(item["assertions"], list) and item["assertions"]
        data = item["data"]
        for key in ("scenario_id", "scenario", "spec", "target_issue", "expected"):
            assert key in data, f"missing data key: {key}"

    @pytest.mark.parametrize("item", STARTER_SCENARIOS, ids=lambda i: i["description"])
    def test_scenario_builds_and_target_issue_resolvable(self, item):
        data = item["data"]
        sim = build(data["scenario"], data["spec"])
        target = data["target_issue"]
        # The simulator must know about the target issue — otherwise the agent
        # can't read it via get_issue_data.
        issue = sim.get_issue_data(target)
        assert issue["number"] == target

    @pytest.mark.parametrize("item", STARTER_SCENARIOS, ids=lambda i: i["description"])
    def test_scenario_uses_registered_builder(self, item):
        assert item["data"]["scenario"] in SCENARIO_BUILDERS
