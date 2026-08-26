"""Tests for llm.prompts satisfaction blocks."""

from llm.prompts import (
    build_decomposition_prompt,
    build_task_generation_prompt,
)


def test_decomposition_prompt_includes_satisfied_block():
    messages = build_decomposition_prompt(
        "grant write to alice on /srv/data",
        [],
        satisfied_requirements_summary="alice read on /srv/data is already granted.",
    )
    content = messages[-1]["content"]
    assert "ALREADY SATISFIED" in content
    assert "PLANNING SCOPE" in content
    assert "alice read on /srv/data is already granted." in content


def test_task_generation_prompt_includes_satisfied_block():
    messages = build_task_generation_prompt(
        "grant write to alice on /srv/data",
        "TOOLS",
        [],
        satisfied_requirements_summary="read already granted",
    )
    content = messages[-1]["content"]
    assert "ALREADY SATISFIED" in content
    assert "read already granted" in content
