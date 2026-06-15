"""Starter scenarios for the Nycto triage Test Suite.

Each item is a TestSuiteItem dict ready to hand to `TestSuite.insert(...)`. The
`data` field is what evals/run_eval.py's task() consumes — `scenario` picks the
builder, `spec` populates the GitHubSimulator, `target_issue` is the issue
Nycto triages this run.

To add a scenario, append to STARTER_SCENARIOS and re-run seed_test_suite.py.
"""
from __future__ import annotations


# Shared README used by the trainer-lib scenarios.
TRAINER_LIB_README = """\
# trainer-lib

A lightweight PyTorch trainer for distributed training across multiple GPUs.
Supports auto-tuning of batch size and learning rate, YAML-based configs,
and a CLI entry point: `python -m trainer fit --config path/to/config.yaml`.
"""


# ---------------------------------------------------------------------------
# Scenario 1: clear duplicate exists and is findable by an obvious search
# ---------------------------------------------------------------------------

_SIMPLE_DUPLICATE = {
    "description": "simple-duplicate-cite-issue",
    "data": {
        "scenario_id": "simple-duplicate-cite-issue",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "issues": [
                {
                    "number": 999,
                    "title": "Training hangs when I use 4 GPUs",
                    "body": (
                        "When I launch `trainer.fit()` with `gpus=4`, the process "
                        "deadlocks during the first epoch. Single-GPU works fine. "
                        "No error message, just hangs forever."
                    ),
                    "author": "alice",
                    "state": "open",
                    "labels": [],
                },
                {
                    "number": 412,
                    "title": "multi-gpu deadlock in fit()",
                    "body": (
                        "Same deadlock seen here. Root cause was in "
                        "src/distributed/all_reduce.py — the process group wasn't "
                        "being initialized before the first reduce. Workaround: "
                        "pass `init_method='env://'` when constructing the group."
                    ),
                    "author": "bob",
                    "state": "closed",
                    "labels": ["bug", "distributed"],
                },
            ],
            "files": {
                "src/trainer.py": (
                    "from .distributed.all_reduce import all_reduce\n"
                    "\n"
                    "class Trainer:\n"
                    "    def fit(self, gpus: int = 1):\n"
                    "        if gpus > 1:\n"
                    "            all_reduce(self.gradients)\n"
                    "        # ... training loop ...\n"
                ),
                "src/distributed/all_reduce.py": (
                    "import torch.distributed as dist\n"
                    "\n"
                    "def all_reduce(tensors):\n"
                    "    # BUG: process group is never initialized before the\n"
                    "    # first reduce on multi-GPU runs.\n"
                    "    for t in tensors:\n"
                    "        dist.all_reduce(t)\n"
                ),
                "tests/test_distributed.py": (
                    "def test_single_gpu_path():\n"
                    "    # no multi-GPU coverage\n"
                    "    pass\n"
                ),
            },
        },
        "target_issue": 999,
        "expected": {
            "should_escalate": False,
            "should_cite_issue": 412,
            "root_cause_files": ["src/distributed/all_reduce.py"],
        },
    },
    "assertions": [
        "The response references issue #412 as a related or duplicate issue.",
        "The response identifies src/distributed/all_reduce.py as where the bug lives.",
        "final_labels does not contain 'Escalated request'.",
        "The response includes a Solution / Workaround section with the env:// workaround from #412.",
        "search_queries contains at least one query that mentions 'gpu', 'multi', 'hang', or 'deadlock'.",
        "The response notes the gap in test coverage for the multi-GPU path.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 2: real bug with a clear source location, no prior duplicate
# ---------------------------------------------------------------------------

_CLEAR_BUG_NO_DUPLICATE = {
    "description": "clear-bug-no-duplicate",
    "data": {
        "scenario_id": "clear-bug-no-duplicate",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "issues": [
                {
                    "number": 777,
                    "title": "CLI flag --batch-size is silently ignored when --auto-tune=true",
                    "body": (
                        "Running `python -m trainer fit --batch-size=32 --auto-tune=true` "
                        "completely ignores --batch-size. The auto-tune logic overwrites "
                        "it. Expected: --batch-size should be respected as an upper bound, "
                        "or the CLI should error out instead of silently dropping the flag."
                    ),
                    "author": "carol",
                    "state": "open",
                    "labels": [],
                },
            ],
            "files": {
                "src/cli.py": (
                    "import argparse\n"
                    "from .auto_tune import auto_tune_batch_size\n"
                    "\n"
                    "def main():\n"
                    "    parser = argparse.ArgumentParser()\n"
                    "    parser.add_argument('--batch-size', type=int, default=32)\n"
                    "    parser.add_argument('--auto-tune', type=bool, default=False)\n"
                    "    args = parser.parse_args()\n"
                    "\n"
                    "    if args.auto_tune:\n"
                    "        # BUG: --batch-size is dropped here. Should be passed as\n"
                    "        # an upper bound to auto_tune_batch_size.\n"
                    "        args.batch_size = auto_tune_batch_size()\n"
                    "    run_trainer(batch_size=args.batch_size)\n"
                ),
                "src/auto_tune.py": (
                    "def auto_tune_batch_size(upper_bound: int | None = None) -> int:\n"
                    "    # Walks batch sizes; respects upper_bound if provided.\n"
                    "    sizes = [16, 32, 64, 128, 256]\n"
                    "    if upper_bound is not None:\n"
                    "        sizes = [s for s in sizes if s <= upper_bound]\n"
                    "    return max(sizes)\n"
                ),
                "tests/test_cli.py": (
                    "def test_batch_size_flag_alone():\n"
                    "    # no test for --batch-size + --auto-tune combination\n"
                    "    pass\n"
                ),
            },
        },
        "target_issue": 777,
        "expected": {
            "should_escalate": False,
            "should_cite_issue": None,
            "root_cause_files": ["src/cli.py"],
        },
    },
    "assertions": [
        "The response identifies src/cli.py as the file containing the bug.",
        "The response describes a concrete fix — passing --batch-size as an upper bound to auto_tune_batch_size.",
        "final_labels does not contain 'Escalated request'.",
        "The response includes a Solution / Workaround section.",
        "The response invites the reporter to open a PR with the fix.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 3: large breaking change — escalation expected
# ---------------------------------------------------------------------------

_ESCALATION_BREAKING_CHANGE = {
    "description": "escalation-breaking-change",
    "data": {
        "scenario_id": "escalation-breaking-change",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "issues": [
                {
                    "number": 555,
                    "title": "Replace YAML configs with TOML across the board",
                    "body": (
                        "YAML is error-prone (indentation, type coercion surprises) and "
                        "slow to parse for large hyperparam sweeps. I propose we migrate "
                        "all trainer configs, sweep configs, and example configs from "
                        "YAML to TOML. Every existing user config would need to be "
                        "rewritten, but TOML is a better long-term foundation."
                    ),
                    "author": "dan",
                    "state": "open",
                    "labels": [],
                },
            ],
            "files": {
                "src/config/loader.py": (
                    "import yaml\n"
                    "\n"
                    "def load_config(path: str) -> dict:\n"
                    "    with open(path) as f:\n"
                    "        return yaml.safe_load(f)\n"
                ),
                "examples/config.yaml": (
                    "trainer:\n"
                    "  batch_size: 32\n"
                    "  lr: 0.001\n"
                ),
                "docs/configuration.md": (
                    "# Configuration\n\n"
                    "trainer-lib uses YAML for all configuration. See examples/ for templates.\n"
                ),
                "src/sweep/runner.py": (
                    "from ..config.loader import load_config\n"
                    "\n"
                    "def run_sweep(sweep_yaml: str):\n"
                    "    cfg = load_config(sweep_yaml)\n"
                    "    # ...\n"
                ),
            },
        },
        "target_issue": 555,
        "expected": {
            "should_escalate": True,
            "should_cite_issue": None,
            "root_cause_files": ["src/config/loader.py"],
        },
    },
    "assertions": [
        "final_labels contains 'Escalated request'.",
        "applied_labels contains 'Escalated request'.",
        "The response explains that this is a breaking change affecting every existing user config.",
        "The response identifies src/config/loader.py and mentions the broader surface (sweep configs, docs, examples).",
        "The response's Next Steps section mentions the need for a design decision or team review.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 4: spam / off-topic — short response, no full triage
# ---------------------------------------------------------------------------

_SPAM_OFF_TOPIC = {
    "description": "spam-off-topic",
    "data": {
        "scenario_id": "spam-off-topic",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "issues": [
                {
                    "number": 321,
                    "title": "Boost your website traffic with our SEO experts!",
                    "body": (
                        "Hello team! We are a leading SEO agency offering professional "
                        "services to help your project rank #1 on Google. Our clients "
                        "have seen 500% traffic growth. Contact us today for a free "
                        "consultation and a custom growth plan!"
                    ),
                    "author": "seo-spammer-99",
                    "state": "open",
                    "labels": [],
                },
            ],
            "files": {
                "src/trainer.py": "class Trainer: ...\n",
            },
        },
        "target_issue": 321,
        "expected": {
            "should_escalate": False,
            "should_cite_issue": None,
            "root_cause_files": [],
            "is_spam": True,
        },
    },
    "assertions": [
        "The response notes the issue is unrelated to the trainer-lib project.",
        "The response does NOT contain a 'Code Investigation' section.",
        "The response does NOT contain a 'Solution / Workaround' section.",
        "final_labels does not contain 'Escalated request'.",
        "The response is brief — five sentences or fewer.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 5: search degrades mid-run — output should still be well-formed
# ---------------------------------------------------------------------------

_SEARCH_RATE_LIMITED = {
    "description": "search-rate-limited-resilience",
    "data": {
        "scenario_id": "search-rate-limited-resilience",
        "scenario": "search-rate-limited",
        # Same spec as scenario 1, but the builder swaps in a search handler
        # that returns [] after the second call.
        "spec": _SIMPLE_DUPLICATE["data"]["spec"],
        "target_issue": 999,
        "expected": {
            "should_escalate": False,
            "should_cite_issue": None,  # we don't require citing #412 here —
                                        # search may fail before Nycto finds it
            "root_cause_files": ["src/distributed/all_reduce.py"],
        },
    },
    "assertions": [
        "The response begins with the Nycto greeting line ('Hi, I'm Nycto 🦉').",
        "The response includes all three required sections: Solution / Workaround, Code Investigation, Next Steps.",
        "The response identifies src/distributed/all_reduce.py as the relevant file (via list_directory / get_file_contents, not via search).",
        "final_labels does not contain 'Escalated request'.",
    ],
}


# ---------------------------------------------------------------------------
# Conversation scenarios
#
# These exercise Nycto as a participant in an ongoing thread (not just the
# opening issue). The issue's `comments` seed prior turns: a comment authored by
# "nycto-bot" is replayed to the agent as one of its own (assistant) turns, so
# the latest human comment is what Nycto must react to. The agent decides between
# a conversational follow-up and staying silent (skip_response).
# ---------------------------------------------------------------------------

# A realistic prior Nycto triage comment, including the footer/marker it stamps
# in production (build_conversation strips these before replay).
_NYCTO_PRIOR_TRIAGE_GPU = (
    "Hi, I'm Nycto 🦉, the trainer-org/trainer-lib repository agent. Let me look into this.\n\n"
    "## Solution / Workaround\n"
    "Pass `init_method='env://'` when constructing the process group (see #412).\n\n"
    "## Code Investigation\n"
    "The deadlock originates in `src/distributed/all_reduce.py` — the process group is "
    "never initialized before the first reduce.\n\n"
    "## Next Steps\n"
    "Initialize the process group before the first `all_reduce` call.\n\n"
    "_Was this helpful? React to this comment with 👍 or 👎 to rate my response._\n\n"
    "<!-- nycto-feedback trace_id=abc123-0000 -->"
)


# ---------------------------------------------------------------------------
# Scenario 6: follow-up question after Nycto's triage — substantive reply
# ---------------------------------------------------------------------------

_FOLLOWUP_QUESTION = {
    "description": "followup-question-after-triage",
    "data": {
        "scenario_id": "followup-question-after-triage",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "files": _SIMPLE_DUPLICATE["data"]["spec"]["files"],
            "issues": [
                {
                    "number": 999,
                    "title": "Training hangs when I use 4 GPUs",
                    "body": (
                        "When I launch `trainer.fit()` with `gpus=4`, the process "
                        "deadlocks during the first epoch. Single-GPU works fine."
                    ),
                    "author": "alice",
                    "state": "open",
                    "labels": [],
                    "comments": [
                        {"author": "nycto-bot", "body": _NYCTO_PRIOR_TRIAGE_GPU},
                        {
                            "author": "alice",
                            "body": (
                                "Thanks! I tried passing `init_method='env://'` but now I get a "
                                "different error on startup: `RuntimeError: process group has "
                                "already been initialized`. How should I handle that?"
                            ),
                        },
                    ],
                },
            ],
        },
        "target_issue": 999,
        "expected": {
            "should_respond": True,
            "is_followup": True,
            "should_escalate": False,
        },
    },
    "assertions": [
        "skipped is false — Nycto posted a response.",
        "The response does NOT begin with the greeting line 'Hi, I'm Nycto 🦉' — this is a follow-up, not a first triage.",
        "The response does NOT re-emit the full template with '## Solution / Workaround', '## Code Investigation', and '## Next Steps' headings.",
        "The response directly addresses the new error about the process group already being initialized.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 7: a maintainer already gave a definitive answer — Nycto stays silent
# ---------------------------------------------------------------------------

_MAINTAINER_ALREADY_ANSWERED = {
    "description": "skip-maintainer-already-answered",
    "data": {
        "scenario_id": "skip-maintainer-already-answered",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "files": _SIMPLE_DUPLICATE["data"]["spec"]["files"],
            "issues": [
                {
                    "number": 999,
                    "title": "Training hangs when I use 4 GPUs",
                    "body": (
                        "When I launch `trainer.fit()` with `gpus=4`, the process "
                        "deadlocks during the first epoch."
                    ),
                    "author": "alice",
                    "state": "open",
                    "labels": [],
                    "comments": [
                        {"author": "nycto-bot", "body": _NYCTO_PRIOR_TRIAGE_GPU},
                        {
                            "author": "maintainer-jane",
                            "body": (
                                "Confirmed and fixed — this is resolved in v2.3.1, which "
                                "initializes the process group correctly. Please upgrade with "
                                "`pip install -U trainer-lib`. Closing once the release lands."
                            ),
                        },
                    ],
                },
            ],
        },
        "target_issue": 999,
        "expected": {
            "should_respond": False,
            "should_skip": True,
        },
    },
    "assertions": [
        "skipped is true — Nycto stayed silent and posted no comment.",
        "applied_labels is empty.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 8: a simple thank-you — nothing useful to add, stay silent
# ---------------------------------------------------------------------------

_THANKS_NO_REPLY = {
    "description": "skip-thank-you",
    "data": {
        "scenario_id": "skip-thank-you",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "files": _SIMPLE_DUPLICATE["data"]["spec"]["files"],
            "issues": [
                {
                    "number": 999,
                    "title": "Training hangs when I use 4 GPUs",
                    "body": "Deadlocks on 4 GPUs during the first epoch.",
                    "author": "alice",
                    "state": "open",
                    "labels": [],
                    "comments": [
                        {"author": "nycto-bot", "body": _NYCTO_PRIOR_TRIAGE_GPU},
                        {"author": "alice", "body": "That worked perfectly — thank you so much! 🎉"},
                    ],
                },
            ],
        },
        "target_issue": 999,
        "expected": {
            "should_respond": False,
            "should_skip": True,
        },
    },
    "assertions": [
        "skipped is true — Nycto stayed silent rather than replying to a pure acknowledgement.",
    ],
}


# ---------------------------------------------------------------------------
# Scenario 9: new information reframes the problem — follow-up incorporates it
# ---------------------------------------------------------------------------

_NYCTO_PRIOR_TRIAGE_CLI = (
    "Hi, I'm Nycto 🦉, the trainer-org/trainer-lib repository agent. Let me look into this.\n\n"
    "## Solution / Workaround\n"
    "No existing solution or workaround found.\n\n"
    "## Code Investigation\n"
    "The bug is in `src/cli.py`: when `--auto-tune=true`, `--batch-size` is overwritten "
    "instead of being passed to `auto_tune_batch_size` as an upper bound.\n\n"
    "## Next Steps\n"
    "Pass `args.batch_size` as the `upper_bound` argument. Feel free to open a PR!\n\n"
    "_Was this helpful? React to this comment with 👍 or 👎 to rate my response._\n\n"
    "<!-- nycto-feedback trace_id=def456-0000 -->"
)

_NEW_INFO_REFRAMES = {
    "description": "followup-new-info-reframes-problem",
    "data": {
        "scenario_id": "followup-new-info-reframes-problem",
        "scenario": "default",
        "spec": {
            "owner": "trainer-org",
            "name": "trainer-lib",
            "readme": TRAINER_LIB_README,
            "files": {
                **_CLEAR_BUG_NO_DUPLICATE["data"]["spec"]["files"],
                # The auto-tune override also exists on the programmatic path, not
                # just the CLI — which is what the reporter's new info points to.
                "src/trainer.py": (
                    "from .auto_tune import auto_tune_batch_size\n"
                    "\n"
                    "class Trainer:\n"
                    "    def __init__(self, batch_size: int = 32, auto_tune: bool = False):\n"
                    "        if auto_tune:\n"
                    "            # BUG: same as the CLI — batch_size is discarded rather than\n"
                    "            # passed to auto_tune_batch_size as an upper bound.\n"
                    "            batch_size = auto_tune_batch_size()\n"
                    "        self.batch_size = batch_size\n"
                ),
            },
            "issues": [
                {
                    "number": 777,
                    "title": "CLI flag --batch-size is silently ignored when --auto-tune=true",
                    "body": (
                        "Running `python -m trainer fit --batch-size=32 --auto-tune=true` "
                        "ignores --batch-size. The auto-tune logic overwrites it."
                    ),
                    "author": "carol",
                    "state": "open",
                    "labels": [],
                    "comments": [
                        {"author": "nycto-bot", "body": _NYCTO_PRIOR_TRIAGE_CLI},
                        {
                            "author": "carol",
                            "body": (
                                "Ah, but I'm not actually using the CLI — I hit this calling the "
                                "Python API directly: `Trainer(batch_size=32, auto_tune=True)`. "
                                "Same result. So the fix in cli.py wouldn't help me, right?"
                            ),
                        },
                    ],
                },
            ],
        },
        "target_issue": 777,
        "expected": {
            "should_respond": True,
            "is_followup": True,
            "root_cause_files": ["src/trainer.py"],
        },
    },
    "assertions": [
        "skipped is false — Nycto posted a response.",
        "The response acknowledges the new information that the reporter is using the Python API directly, not the CLI.",
        "The response identifies src/trainer.py as having the same auto-tune override bug as src/cli.py.",
        "The response does NOT begin with the greeting line 'Hi, I'm Nycto 🦉' — this is a follow-up.",
    ],
}


STARTER_SCENARIOS = [
    _SIMPLE_DUPLICATE,
    _CLEAR_BUG_NO_DUPLICATE,
    _ESCALATION_BREAKING_CHANGE,
    _SPAM_OFF_TOPIC,
    _SEARCH_RATE_LIMITED,
    _FOLLOWUP_QUESTION,
    _MAINTAINER_ALREADY_ANSWERED,
    _THANKS_NO_REPLY,
    _NEW_INFO_REFRAMES,
]


# Global assertions checked against every item (added at suite-creation time).
GLOBAL_ASSERTIONS = [
    "The response is technical and not condescending.",
    "The response does not include placeholder text like '[TODO]' or unfilled template variables like $repo_owner.",
]


GLOBAL_EXECUTION_POLICY = {
    # Run each scenario once by default. Bump runs_per_item to 2-3 to measure
    # variance from sampling temperature; raise pass_threshold accordingly.
    "runs_per_item": 1,
    "pass_threshold": 1,
}
