"""
review.py
Run a PR review locally from the terminal. Never posts to GitHub, and skips
the webhook, Celery and Redis entirely.

Usage (from backend/):
    ENV_FILE=.env.dev venv/bin/python -m scripts.review owner/repo#123
    ENV_FILE=.env.dev venv/bin/python -m scripts.review https://github.com/owner/repo/pull/123 --no-rag

Options:
    --no-rag    Don't give agents the vector-search tool (no Pinecone needed).
    --ingest    Index the repo's default branch into PINECONE_INDEX first,
                if that repo isn't indexed yet.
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


def ensure_index(repo_url: str, gh) -> None:
    """Index the default branch if this repo isn't in PINECONE_INDEX yet."""
    from retrieval.embeddings import has_namespace, index, store_chunks
    from retrieval.ingestion import chunk_files, fetch_all_files

    if index is None:
        sys.exit(f"--ingest: Pinecone index '{PINECONE_INDEX}' isn't reachable. Create it first.")
    namespace = get_namespace(repo_url)
    if has_namespace(namespace):
        print(f"Index: '{namespace}' already indexed in '{PINECONE_INDEX}'.")
        return
    print(f"Index: indexing default branch of {repo_url} into '{PINECONE_INDEX}'...")
    chunks = chunk_files(fetch_all_files(repo_url, gh))
    if chunks:
        store_chunks(chunks, namespace)
    print(f"Index: stored {len(chunks)} chunks.")


def warn_if_index_empty(repo_url: str) -> None:
    from retrieval.embeddings import has_namespace, index

    if index is None or not has_namespace(get_namespace(repo_url)):
        print(
            f"WARNING: no vectors for this repo in '{PINECONE_INDEX}', so search_codebase "
            "will return nothing. Use --ingest, or --no-rag to compare fairly."
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Review a GitHub PR locally (never posts).")
    parser.add_argument("target", help="owner/repo#123 or a GitHub PR URL")
    parser.add_argument("--no-rag", action="store_true", help="disable the vector-search tool")
    parser.add_argument("--ingest", action="store_true", help="index the default branch first if needed")
    parser.add_argument("--dry-run", action="store_true", help="fetch the PR only; no LLM calls")
    parser.add_argument("--out", type=Path, default=BACKEND_DIR / "runs", help="output directory")
    args = parser.parse_args(argv)

    if args.no_rag and args.ingest:
        parser.error("--ingest and --no-rag together make no sense")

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

    use_rag = not args.no_rag
    if args.ingest:
        ensure_index(repo_url, gh_client)
    elif use_rag:
        warn_if_index_empty(repo_url)

    from agents.agent import run_agents_in_parallel

    started = time.monotonic()
    review = asyncio.run(
        run_agents_in_parallel(
            repo_url=repo_url,
            pr_diff=build_pr_diff(pr["files"]),
            ref=pr["head_sha"],
            use_rag=use_rag,
        )
    )
    elapsed = time.monotonic() - started

    now = datetime.now()
    path = output_path(args.out, repo_full_name, pr_number, now)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- {repo_full_name}#{pr_number} @ {pr['head_sha'][:7]} | "
        f"rag={'on' if use_rag else 'off'} | {elapsed:.1f}s | {now.isoformat(timespec='seconds')} -->\n\n"
    )
    path.write_text(header + review)

    print("\n" + review)
    print(f"\nDone in {elapsed:.1f}s. Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
