"""Tests for intent readiness checks."""

from __future__ import annotations

from django.test import override_settings

from helpers.intent.readiness import (
    assess_intent_readiness,
    can_accept_empty_tasks,
    consolidate_intent_text,
    intent_implies_filesystem_target,
    is_no_action_sentinel,
    readiness_candidate_text,
)


def test_intent_implies_filesystem_target_relative_filename():
    assert intent_implies_filesystem_target("Deny write access on file test1.txt")


def test_intent_implies_filesystem_target_absolute_path():
    assert intent_implies_filesystem_target("grant read on /srv/x/file.txt")


def test_consolidate_intent_text_includes_user_answers():
    text = consolidate_intent_text(
        "Deny write access on file test1.txt",
        [{"role": "user", "content": "to everyone"}],
        {"who": "everyone", "what": "deny write", "where": None},
    )
    assert "test1.txt" in text
    assert "to everyone" in text
    assert "who=everyone" in text


def test_assess_intent_readiness_rejects_relative_path():
    result = assess_intent_readiness(
        "Deny write access for everyone on file test1.txt"
    )
    assert result.ready is False
    assert "where" in result.missing_dimensions
    assert result.question


def test_assess_intent_readiness_accepts_existing_sandbox_path(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    target = sandbox / "test1.txt"
    target.write_text("data", encoding="utf-8")
    test_path = str(target)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = assess_intent_readiness(
            f"Deny write access for everyone on {test_path}"
        )
    assert result.ready is True


def test_assess_intent_readiness_rejects_missing_file(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    missing = str(sandbox / "no_such_file.txt")

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = assess_intent_readiness(
            f"Deny write access for everyone on {missing}"
        )
    assert result.ready is False
    assert "where" in result.missing_dimensions
    assert "does not exist" in (result.question or "")


def test_assess_intent_readiness_accepts_read_write_shorthand_intent(tmp_path):
    sandbox = tmp_path / "sandbox"
    subfolder = sandbox / "subfolder"
    subfolder.mkdir(parents=True)
    test_path = str(subfolder)

    with override_settings(SANDBOX_ROOT=str(sandbox), ALLOWED_PATHS=str(sandbox)):
        result = assess_intent_readiness(
            f"Allow read/write access to everyone on folder {test_path} "
            "but restrict file deletion to only the file owner"
        )
    assert result.ready is True


def test_is_no_action_sentinel():
    assert is_no_action_sentinel("Do nothing")
    assert is_no_action_sentinel("no action required")
    assert not is_no_action_sentinel("grant read to alice")


def test_readiness_candidate_text_uses_consolidated_for_no_action():
    text = readiness_candidate_text(
        "Do nothing",
        "Deny write on file test1.txt",
        [{"role": "user", "content": "to everyone"}],
        {"who": "everyone", "what": "deny write", "where": None},
    )
    assert "test1.txt" in text
    assert "everyone" in text


def test_can_accept_empty_tasks_true_with_existing_paths():
    path = "/srv/data/file.txt"
    records = [{"path": path, "exists": True}]
    assert can_accept_empty_tasks(path + " grant read", records, [], []) is True


def test_can_accept_empty_tasks_false_for_relative_only_intent():
    assert (
        can_accept_empty_tasks(
            "Deny write access on file test1.txt",
            [],
            [],
            [],
        )
        is False
    )


def test_can_accept_empty_tasks_false_when_tasks_filtered():
    tasks = [{"task_id": "t_1", "description": "x"}]
    assert can_accept_empty_tasks("/srv/a", [], tasks, []) is False
