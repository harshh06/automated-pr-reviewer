import os
from github import Github

import shared.config  # noqa: F401  (loads the env file)

# Filter extensions for code ingestion
ALLOWED_EXTENSIONS = {".py", ".ts", ".js", ".tsx", ".java", ".go", ".rb", ".cpp", ".md"}
IGNORED_DIRS = {"node_modules", ".git", "build", "dist", "__pycache__"}

# Approximating 500-1000 tokens using character length
CHUNK_SIZE = 3000
CHUNK_OVERLAP = 750  # 25% overlap keeps function context across chunk boundaries

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
gh_client = Github(GITHUB_TOKEN) if GITHUB_TOKEN else None

def is_allowed(file_path: str):
    # Check directory
    if any(ignored in file_path.split('/') for ignored in IGNORED_DIRS):
        return False
    # Check extension
    _, ext = os.path.splitext(file_path)
    if ext not in ALLOWED_EXTENSIONS:
        return False
    return True

def list_indexable_paths(repo, ref: str) -> list:
    """Paths at `ref` that ingestion would index. One API call (recursive git tree)."""
    tree = repo.get_git_tree(ref, recursive=True)
    return [e.path for e in tree.tree if e.type == "blob" and is_allowed(e.path)]


def fetch_all_files(repo_url: str, client: Github = None):
    """Recursively fetch repository files via PyGithub for full ingestion."""
    client = client or gh_client
    if not client:
        print("WARNING: GITHUB_TOKEN not set. Cannot fetch all files.")
        return []

    repo_name = repo_url.replace("https://github.com/", "").replace("http://github.com/", "")
    repo = client.get_repo(repo_name)

    files = []
    try:
        # Using git_tree for recursive fetch is way more API-efficient than get_contents("") recursively
        for path in list_indexable_paths(repo, repo.default_branch):
            file_content = repo.get_contents(path)
            try:
                text = file_content.decoded_content.decode("utf-8")
                files.append({"file_path": path, "content": text})
                print(f"Fetched {path}")
            except Exception as e:
                print(f"Skipping {path} due to decode error: {e}")
    except Exception as e:
        print(f"Error fetching full repo tree: {e}")

    return files

def fetch_specific_files(repo_url: str, changed_files: list, ref: str = None, client: Github = None):
    """Fetch only the specific changed files for incremental indexing."""
    client = client or gh_client
    if not client:
        return []
        
    repo_name = repo_url.replace("https://github.com/", "").replace("http://github.com/", "")
    repo = client.get_repo(repo_name)
    
    files = []
    for file_path in changed_files:
        if is_allowed(file_path):
            try:
                kwargs = {}
                if ref:
                    kwargs["ref"] = ref
                file_content = repo.get_contents(file_path, **kwargs)
                text = file_content.decoded_content.decode("utf-8")
                files.append({"file_path": file_path, "content": text})
            except Exception as e:
                print(f"Skipped {file_path}: {e}")
    return files

def chunk_files(files: list):
    """Chunks documents into overlapping pieces."""
    chunks = []
    for f in files:
        file_path = f["file_path"]
        content = f["content"]
        
        start = 0
        content_length = len(content)
        
        while start < content_length:
            end = min(start + CHUNK_SIZE, content_length)
            chunk_text = content[start:end]
            
            # Approximate line numbers based on character offsets
            start_line = content.count('\n', 0, start) + 1
            end_line = content.count('\n', 0, end) + 1
            
            chunks.append({
                "file_path": file_path,
                "content": f"File: {file_path}\n" + chunk_text,
                "start_line": start_line,
                "end_line": end_line
            })
            
            if start + CHUNK_SIZE >= content_length:
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
            
    return chunks
