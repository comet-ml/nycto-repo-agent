"""Unit tests for nycto.identity — recognizing Nycto's own comments."""
from nycto import identity
from nycto import triage as nycto


class TestParseTraceId:
    def test_extracts_trace_id(self):
        body = "Triage text.\n\n<!-- nycto-feedback trace_id=abc-123-def -->"
        assert identity.parse_trace_id(body) == "abc-123-def"

    def test_returns_none_without_marker(self):
        assert identity.parse_trace_id("Just a normal comment.") is None

    def test_returns_none_for_empty(self):
        assert identity.parse_trace_id("") is None
        assert identity.parse_trace_id(None) is None

    def test_round_trips_with_nycto_marker(self):
        # Guard against the producer (nycto.triage) and the identity parser drifting.
        trace_id = "0123abcd-4567-89ef-0123-456789abcdef"
        assert identity.parse_trace_id(nycto._feedback_marker(trace_id)) == trace_id


class TestHasFeedbackMarker:
    def test_true_with_marker(self):
        assert identity.has_feedback_marker("x <!-- nycto-feedback trace_id=a-1 -->")

    def test_false_without_marker(self):
        assert identity.has_feedback_marker("plain comment") is False


class TestIsNyctoComment:
    def test_marker_is_authoritative_regardless_of_author(self):
        body = "reply <!-- nycto-feedback trace_id=a-1 -->"
        assert identity.is_nycto_comment("some-human", body, bot_login="nycto-bot")

    def test_matches_bot_login_case_insensitively(self):
        assert identity.is_nycto_comment("Nycto-Bot", "no marker", bot_login="nycto-bot")

    def test_human_author_without_marker_is_not_nycto(self):
        assert identity.is_nycto_comment("alice", "hi", bot_login="nycto-bot") is False

    def test_no_bot_login_falls_back_to_marker_only(self):
        # With no resolvable bot login, only the marker can identify Nycto.
        assert identity.is_nycto_comment("alice", "no marker", bot_login=None) is False
        assert identity.is_nycto_comment(
            "alice", "x <!-- nycto-feedback trace_id=a-1 -->", bot_login=None
        )
