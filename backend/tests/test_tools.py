from types import SimpleNamespace

import pytest
from github import GithubException

import agents.agent as agent
import agents.tools as tools
import retrieval.embeddings as embeddings
from agents.agent import answer_or_failure, call_tool_node
from agents.tools import MAX_FILE_CHARS, ToolError, grep_code, list_files, read_file, search_codebase, set_tool_context
from shared.tracing import end_trace, start_trace


def item(path, type_):
    return SimpleNamespace(path=path, name=path.rsplit("/", 1)[-1], type=type_)


def text_file(text):
    return SimpleNamespace(decoded_content=text.encode("utf-8"))


class FakeRepo:
    """Stands in for PyGithub's Repository. `contents` maps path -> result or exception."""
    def __init__(self, contents):
        self.contents = contents
        self.calls = []

    def get_contents(self, path, ref=None):
        self.calls.append((path, ref))
        result = self.contents[path]
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def repo(monkeypatch):
    fake = FakeRepo({})
    client = SimpleNamespace(get_repo=lambda name: fake, search_code=lambda query: [])
    monkeypatch.setattr(tools, "gh_client", client)
    set_tool_context("acme_app", "https://github.com/acme/app", "abc123")
    return fake


def not_found():
    return GithubException(404, {"message": "Not Found"}, None)


# --- list_files ---------------------------------------------------------------

def test_list_files_shows_files_not_just_dirs(repo):
    # The contents API says "file", not "blob". The old check hid every file.
    repo.contents[""] = [item("src", "dir"), item("Dockerfile", "file"), item("node_modules", "dir")]
    out = list_files("")
    assert "[DIR]  src" in out
    assert "[FILE] Dockerfile" in out
    assert "node_modules" not in out


def test_list_files_reads_the_pr_commit(repo):
    repo.contents["src"] = [item("src/a.py", "file")]
    list_files("src")
    assert repo.calls == [("src", "abc123")]


def test_list_files_missing_dir_is_a_normal_answer(repo):
    repo.contents["nope"] = not_found()
    assert "does not exist" in list_files("nope")


def test_list_files_real_failure_raises(repo):
    repo.contents[""] = GithubException(500, {"message": "boom"}, None)
    with pytest.raises(GithubException):
        list_files("")


# --- read_file ----------------------------------------------------------------

def test_read_file_reads_non_code_files(repo):
    # Previously filtered by the indexing allow-list, so this said "not found".
    repo.contents["requirements.txt"] = text_file("flask==2.0\n")
    assert read_file("requirements.txt") == "flask==2.0\n"


def test_read_file_truncates_long_files(repo):
    repo.contents["big.py"] = text_file("x" * (MAX_FILE_CHARS + 500))
    out = read_file("big.py")
    assert out.startswith("x" * 100)
    assert "truncated" in out and len(out) < MAX_FILE_CHARS + 200


def test_read_file_missing_is_a_normal_answer(repo):
    repo.contents["gone.py"] = not_found()
    assert "does not exist" in read_file("gone.py")


def test_read_file_directory_and_binary(repo):
    repo.contents["src"] = [item("src/a.py", "file")]
    repo.contents["logo.png"] = SimpleNamespace(decoded_content=b"\x89PNG\xff\xfe")
    assert "is a directory" in read_file("src")
    assert "binary" in read_file("logo.png")


def test_tools_raise_without_repo_context(repo):
    set_tool_context("", "", None)
    with pytest.raises(ToolError):
        read_file("a.py")


# --- grep_code / search_codebase -----------------------------------------------

def test_grep_code_api_failure_raises(monkeypatch, repo):
    def boom(query):
        raise GithubException(403, {"message": "rate limited"}, None)
    monkeypatch.setattr(tools.gh_client, "search_code", boom)
    with pytest.raises(GithubException):
        grep_code("password")


def test_grep_code_no_hits_is_a_normal_answer(repo):
    assert "No occurrences" in grep_code("password")


def test_search_without_pinecone_raises_instead_of_no_matches(monkeypatch, repo):
    monkeypatch.setattr(embeddings, "index", None)
    with pytest.raises(RuntimeError, match="not available"):
        search_codebase("where is auth handled?")


# --- the agent loop records tool failures as errors ------------------------------

def test_failing_tool_is_recorded_as_error_and_reported_to_model(monkeypatch, repo):
    repo.contents[""] = GithubException(500, {"message": "boom"}, None)
    state = {
        "messages": [{"role": "assistant", "tool_calls": [{"name": "list_files", "args": {"directory": ""}}]}],
        "domain": "Security", "namespace": "acme_app",
        "repo_url": "https://github.com/acme/app", "ref": "abc123", "use_rag": False,
    }
    trace = start_trace()
    out = call_tool_node(state)
    end_trace()

    tool_events = [e for e in trace.events if e["kind"] == "tool"]
    assert tool_events[0]["error"] and "GithubException" in tool_events[0]["error"]
    assert out["messages"][0]["content"].startswith("Error executing list_files")


# --- empty agent answers ---------------------------------------------------------

def test_empty_answer_becomes_explicit_failure():
    trace = start_trace()
    out = answer_or_failure("Security", "   ")
    end_trace()
    assert "REVIEW UNAVAILABLE" in out and "Do not report this as 'no issues'" in out
    assert trace.summary()["totals"]["errors"] == 1


def test_real_answer_passes_through():
    assert answer_or_failure("Security", "Found SQL injection") == "Found SQL injection"
