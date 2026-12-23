"""
review.py
Run a PR review locally from the terminal. Never posts to GitHub, and skips
the webhook, Celery and Redis entirely.

Usage (from backend/):
    ENV_FILE=.env.dev venv/bin/python -m scripts.review owner/repo#123
    ENV_FILE=.env.dev venv/bin/python -m scripts.review https://github.com/owner/repo/pull/123 --no-rag

With RAG on (the default), a repo that isn't in PINECONE_INDEX yet is indexed
automatically (default branch only). Repos with more than AUTO_INDEX_MAX_FILES
indexable files ask for confirmation first. If the index is unreachable or
indexing is declined, the review runs with RAG off and the output says so.

Options:
    --no-rag    Don't give agents the vector-search tool (no Pinecone needed).
    --yes       Index large repos without asking (for scripts).
    --dry-run   Fetch the PR and print the diff summary, but don't call the LLM.
    --out DIR   Where to write the review (default: backend/runs/).
"""
import argparse
import asyncio
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import shared.config  # noqa: F401  (loads ENV_FILE before anything reads os.environ)
from shared.config import BACKEND_DIR, PINECONE_INDEX
from shared.utils import build_pr_diff, get_namespace

_SHORT_RE = re.compile(r"^(?P<repo>[\w.-]+/[\w.-]+)#(?P<num>\d+)$")
_URL_RE = re.compile(r"^https?://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/pull/(?P<num>\d+)/?$")


def parse_target(target: str) -> tuple[str, int]:
    """'owner/repo#123' or a GitHub PR URL -> ('owner/repo', 123)."""
    target = target.strip()
    for pattern in (_SHORT_RE, _URL_RE):
        m = pattern.match(target)
        if m:
            return m.group("repo"), int(m.group("num"))
    raise ValueError(
        f"Can't parse '{target}'. Use owner/repo#123 or https://github.com/owner/repo/pull/123"
    )


def output_path(out_dir: Path, repo: str, pr_number: int, now: datetime) -> Path:
    stamp = now.strftime("%Y-%m-%dT%H%M%S")
    return out_dir / f"{stamp}_{repo.replace('/', '_')}_pr{pr_number}.md"


def fetch_pr(gh, repo_full_name: str, pr_number: int) -> dict:
    """Fetch PR metadata and changed files in the same shape the webhook uses."""
    pr = gh.get_repo(repo_full_name).get_pull(pr_number)
    files = [
        {
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "patch": getattr(f, "patch", None) or "",
        }
        for f in pr.get_files()
    ]
    return {
        "title": pr.title,
        "author": pr.user.login,
        "head_sha": pr.head.sha,
        "state": pr.state,
        "files": files,
    }


AUTO_INDEX_MAX_FILES = 300  # above this, ask before indexing


def confirm(question: str, assume_yes: bool) -> bool:
    """Ask y/N on the terminal. Without a terminal (scripts, CI), only --yes says yes."""
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def prepare_index(repo_url: str, repo_full_name: str, gh, assume_yes: bool) -> bool:
    """
    Make sure the repo's default branch is in PINECONE_INDEX, indexing it if needed.
    Returns True if RAG can be used, False to run the review with RAG off.
    """
    # Imported here: retrieval.embeddings contacts Pinecone at import time.
    from retrieval.embeddings import has_namespace, index, store_chunks
    from retrieval.ingestion import chunk_files, fetch_all_files, list_indexable_paths

    if index is None:
        print(
            f"Index: Pinecone index '{PINECONE_INDEX}' isn't reachable, so this review "
            "runs with RAG off. Create the index, or pass --no-rag to skip this check."
        )
        return False

    namespace = get_namespace(repo_url)
    if has_namespace(namespace):
        print(f"Index: '{namespace}' is already indexed in '{PINECONE_INDEX}'.")
        return True

    repo = gh.get_repo(repo_full_name)
    n_files = len(list_indexable_paths(repo, repo.default_branch))
    if n_files > AUTO_INDEX_MAX_FILES and not confirm(
        f"Index: {repo_full_name} has {n_files} indexable files. Indexing means about "
        f"{n_files} GitHub requests plus embedding calls on your Gemini quota. Continue?",
        assume_yes,
    ):
        print("Index: skipped, so this review runs with RAG off. Use --yes to index without asking.")
        return False

    print(f"Index: indexing {n_files} files from the default branch into '{PINECONE_INDEX}'...")
    chunks = chunk_files(fetch_all_files(repo_url, gh))
    if chunks:
        store_chunks(chunks, namespace)
    print(f"Index: stored {len(chunks)} chunks.")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Review a GitHub PR locally (never posts).")
    parser.add_argument("target", help="owner/repo#123 or a GitHub PR URL")
    parser.add_argument("--no-rag", action="store_true", help="disable the vector-search tool")
    parser.add_argument("--yes", action="store_true", help="index large repos without asking")
    parser.add_argument("--dry-run", action="store_true", help="fetch the PR only; no LLM calls")
    parser.add_argument("--out", type=Path, default=BACKEND_DIR / "runs", help="output directory")
    args = parser.parse_args(argv)

    try:
        repo_full_name, pr_number = parse_target(args.target)
    except ValueError as e:
        parser.error(str(e))

    # Imported here so --help and argument errors don't need API keys.
    from retrieval.ingestion import gh_client

    if gh_client is None:
        sys.exit("GITHUB_TOKEN isn't set. Add it to your env file.")

    repo_url = f"https://github.com/{repo_full_name}"
    pr = fetch_pr(gh_client, repo_full_name, pr_number)
    lines = sum(f["additions"] + f["deletions"] for f in pr["files"])
    print(f"PR {repo_full_name}#{pr_number}: {pr['title']!r} by @{pr['author']} ({pr['state']})")
    print(f"     {len(pr['files'])} files, {lines} lines changed, head {pr['head_sha'][:7]}")

    if args.dry_run:
        for f in pr["files"]:
            print(f"     {f['status']:>9}  +{f['additions']:<4} -{f['deletions']:<4} {f['filename']}")
        return 0

    # The header of the saved review records the mode actually used.
    use_rag = not args.no_rag and prepare_index(repo_url, repo_full_name, gh_client, args.yes)

    from agents.agent import run_agents_in_parallel
    from shared.tracing import end_trace, format_summary, start_trace

    now = datetime.now()
    path = output_path(args.out, repo_full_name, pr_number, now)
    trace_path = path.with_suffix(".trace.jsonl")

    # Trace only the review itself (indexing above is a one-off cost).
    trace = start_trace(path=trace_path)
    started = time.monotonic()
    try:
        review = asyncio.run(
            run_agents_in_parallel(
                repo_url=repo_url,
                pr_diff=build_pr_diff(pr["files"]),
                ref=pr["head_sha"],
                use_rag=use_rag,
            )
        )
    finally:
        # Print the summary even if the review failed: that's when it helps most.
        elapsed = time.monotonic() - started
        end_trace()
        summary = trace.summary()
        print("\n" + format_summary(summary))
        print(f"Trace saved to {trace_path}")

    cost = summary["totals"]["cost_usd"]
    header = (
        f"<!-- {repo_full_name}#{pr_number} @ {pr['head_sha'][:7]} | "
        f"rag={'on' if use_rag else 'off'} | {elapsed:.1f}s | ${cost:.4f} | "
        f"trace {trace.run_id} | {now.isoformat(timespec='seconds')} -->\n\n"
    )
    path.write_text(header + review)

    print("\n" + review)
    print(f"\nDone in {elapsed:.1f}s, ${cost:.4f}. Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
