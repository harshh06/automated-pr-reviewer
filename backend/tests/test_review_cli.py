from datetime import datetime
from pathlib import Path

import pytest

from scripts.review import output_path, parse_target
from shared.utils import build_pr_diff


@pytest.mark.parametrize(
    "target, expected",
    [
        ("harshh06/my-journal#12", ("harshh06/my-journal", 12)),
        ("org.name/repo_x#1", ("org.name/repo_x", 1)),
        ("https://github.com/psf/requests/pull/6710", ("psf/requests", 6710)),
        ("https://github.com/psf/requests/pull/6710/", ("psf/requests", 6710)),
        ("  psf/requests#3  ", ("psf/requests", 3)),
    ],
)
def test_parse_target_valid(target, expected):
    assert parse_target(target) == expected


@pytest.mark.parametrize(
    "target",
    ["psf/requests", "requests#3", "psf/requests#abc", "https://github.com/psf/requests/issues/3"],
)
def test_parse_target_invalid(target):
    with pytest.raises(ValueError):
        parse_target(target)


def test_output_path_is_flat_and_sortable():
    p = output_path(Path("runs"), "psf/requests", 42, datetime(2026, 12, 17, 9, 5, 3))
    assert p == Path("runs/2026-12-17T090503_psf_requests_pr42.md")


def test_build_pr_diff_handles_missing_patch():
    diff = build_pr_diff([
        {"filename": "a.py", "patch": "@@ -1 +1 @@\n-x\n+y"},
        {"filename": "logo.png", "patch": ""},
    ])
    assert "--- a.py ---\n@@ -1 +1 @@" in diff
    assert "--- logo.png ---\nNo diff extracted" in diff
