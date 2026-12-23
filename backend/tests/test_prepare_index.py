from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import retrieval.embeddings as embeddings
import retrieval.ingestion as ingestion
from scripts import review
from scripts.review import AUTO_INDEX_MAX_FILES, confirm, prepare_index

REPO_URL = "https://github.com/acme/app"
REPO = "acme/app"


@pytest.fixture
def fakes(monkeypatch):
    """Replace every external call prepare_index makes, and record what happened."""
    state = SimpleNamespace(
        indexed=False,
        n_files=10,
        store_chunks=MagicMock(),
        fetch_all_files=MagicMock(return_value=[{"file_path": "a.py", "content": "x = 1"}]),
    )
    monkeypatch.setattr(embeddings, "index", object())  # "index is reachable"
    monkeypatch.setattr(embeddings, "has_namespace", lambda ns: state.indexed)
    monkeypatch.setattr(embeddings, "store_chunks", state.store_chunks)
    monkeypatch.setattr(ingestion, "fetch_all_files", state.fetch_all_files)
    monkeypatch.setattr(ingestion, "list_indexable_paths", lambda repo, ref: ["f.py"] * state.n_files)
    state.gh = MagicMock()
    state.gh.get_repo.return_value = SimpleNamespace(default_branch="main")
    return state


def test_unreachable_index_falls_back_to_no_rag(monkeypatch):
    monkeypatch.setattr(embeddings, "index", None)
    assert prepare_index(REPO_URL, REPO, MagicMock(), assume_yes=True) is False


def test_already_indexed_does_no_work(fakes):
    fakes.indexed = True
    assert prepare_index(REPO_URL, REPO, fakes.gh, assume_yes=False) is True
    fakes.fetch_all_files.assert_not_called()
    fakes.store_chunks.assert_not_called()


def test_small_repo_is_indexed_without_asking(fakes, monkeypatch):
    monkeypatch.setattr(review, "confirm", MagicMock(side_effect=AssertionError("should not ask")))
    assert prepare_index(REPO_URL, REPO, fakes.gh, assume_yes=False) is True
    fakes.store_chunks.assert_called_once()
    assert fakes.store_chunks.call_args.args[1] == "acme_app"  # namespace


def test_large_repo_declined_runs_without_rag(fakes, monkeypatch):
    fakes.n_files = AUTO_INDEX_MAX_FILES + 1
    monkeypatch.setattr(review, "confirm", lambda question, assume_yes: False)
    assert prepare_index(REPO_URL, REPO, fakes.gh, assume_yes=False) is False
    fakes.fetch_all_files.assert_not_called()
    fakes.store_chunks.assert_not_called()


def test_large_repo_with_yes_is_indexed(fakes):
    fakes.n_files = AUTO_INDEX_MAX_FILES + 1
    assert prepare_index(REPO_URL, REPO, fakes.gh, assume_yes=True) is True
    fakes.store_chunks.assert_called_once()


def test_confirm_without_terminal_says_no(monkeypatch):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    assert confirm("Continue?", assume_yes=False) is False
    assert confirm("Continue?", assume_yes=True) is True


@pytest.mark.parametrize("answer, expected", [("y", True), ("YES", True), ("", False), ("n", False)])
def test_confirm_reads_terminal_answer(monkeypatch, answer, expected):
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    assert confirm("Continue?", assume_yes=False) is expected
