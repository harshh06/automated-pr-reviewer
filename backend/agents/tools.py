"""
tools.py
Tools the review agents can call. The docstrings are what the model sees.

Rule: "found nothing" is a normal result (returned as text), but "something
went wrong" raises. The agent loop (call_tool_node) catches exceptions,
records them as errors in the trace, and tells the model the tool failed.
Returning error text instead would make failures look like successes.
"""
from contextvars import ContextVar

from github import GithubException

from retrieval.embeddings import search
from retrieval.ingestion import IGNORED_DIRS, gh_client

MAX_FILE_CHARS = 40_000  # ~10k tokens; longer files are truncated with a note
MAX_GREP_RESULTS = 10

# Async-safe per-request context (each asyncio.Task inherits a snapshot)
_CURRENT_NAMESPACE: ContextVar[str] = ContextVar("_CURRENT_NAMESPACE", default="")
_CURRENT_REPO_URL: ContextVar[str] = ContextVar("_CURRENT_REPO_URL", default="")
_CURRENT_REF: ContextVar[str] = ContextVar("_CURRENT_REF", default="")


class ToolError(Exception):
    """A tool couldn't do its job (as opposed to finding nothing)."""


def set_tool_context(namespace: str, repo_url: str, ref: str = None):
    _CURRENT_NAMESPACE.set(namespace)
    _CURRENT_REPO_URL.set(repo_url)
    _CURRENT_REF.set(ref or "")


def _repo_name() -> str:
    """'owner/repo' for the current review."""
    repo_url = _CURRENT_REPO_URL.get()
    if not repo_url:
        raise ToolError("repository is not set for this review")
    if gh_client is None:
        raise ToolError("GitHub client is not configured (GITHUB_TOKEN missing)")
    return repo_url.replace("https://github.com/", "")


def _repo():
    return gh_client.get_repo(_repo_name())


def _at_pr_commit() -> dict:
    """get_contents() kwargs that read the PR's commit rather than the default branch."""
    ref = _CURRENT_REF.get()
    return {"ref": ref} if ref else {}


def search_codebase(query: str) -> str:
    """Semantic search over the repository's indexed code (default branch). Returns up to 10 code chunks whose meaning is closest to the query. Use it to find where something is handled when you don't know the file or function name."""
    ns = _CURRENT_NAMESPACE.get()
    if not ns:
        raise ToolError("repository namespace is not set for this review")

    results = search(query, ns, top_k=MAX_GREP_RESULTS)  # raises if the index is unavailable
    if not results:
        return "No semantic matches found."

    return "\n\n---\n\n".join(
        f"[Result {i}] File: {r['file_path']} (Line {r['start_line']})\n{r['content']}"
        for i, r in enumerate(results, start=1)
    )


def read_file(file_path: str) -> str:
    """Return the full text of one file at the pull request's commit. Works for any text file, including config and dependency files (e.g. Dockerfile, requirements.txt, package.json). Give the path relative to the repository root."""
    repo = _repo()
    try:
        content = repo.get_contents(file_path, **_at_pr_commit())
    except GithubException as e:
        if e.status == 404:
            return f"File '{file_path}' does not exist at this commit."
        raise

    if isinstance(content, list):
        return f"'{file_path}' is a directory. Use list_files to see what's in it."
    try:
        text = content.decoded_content.decode("utf-8")
    except UnicodeDecodeError:
        return f"'{file_path}' is a binary file and can't be shown as text."

    if len(text) > MAX_FILE_CHARS:
        return (
            text[:MAX_FILE_CHARS]
            + f"\n\n[truncated: showing the first {MAX_FILE_CHARS:,} of {len(text):,} characters]"
        )
    return text


def list_files(directory: str) -> str:
    """List the files and subdirectories in one repository directory at the pull request's commit. Pass an empty string for the repository root."""
    repo = _repo()
    try:
        contents = repo.get_contents(directory or "", **_at_pr_commit())
    except GithubException as e:
        if e.status == 404:
            return f"Directory '{directory}' does not exist at this commit."
        raise

    if not isinstance(contents, list):
        return f"'{directory}' is a file, not a directory. Use read_file to read it."

    entries = []
    for item in contents:
        # The contents API reports "file", "dir", "symlink" or "submodule"
        # (unlike the git trees API, which says "blob" and "tree").
        if item.type == "dir" and item.name not in IGNORED_DIRS:
            entries.append(f"[DIR]  {item.path}")
        elif item.type == "file":
            entries.append(f"[FILE] {item.path}")
    return "\n".join(entries) if entries else f"Directory '{directory or '/'}' is empty."


def grep_code(pattern: str) -> str:
    """Exact text search across the repository using GitHub code search. Returns up to 10 matching file paths (no line numbers). Note: it searches the default branch, not the pull request's changes, and its index can lag behind recent commits. Use read_file to inspect a match."""
    repo_name = _repo_name()
    paths = []
    for r in gh_client.search_code(query=f"{pattern} repo:{repo_name}"):
        paths.append(f"- {r.path}")
        if len(paths) >= MAX_GREP_RESULTS:
            break

    if not paths:
        return f"No occurrences found for: {pattern}"
    return (
        f"Found occurrences in {len(paths)} file(s):\n" + "\n".join(paths)
        + "\n(Use read_file to view a file.)"
    )


agent_tools = [search_codebase, read_file, list_files, grep_code]
