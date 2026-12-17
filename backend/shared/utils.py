def get_namespace(repo_url: str) -> str:
    # "https://github.com/user/repo" → "user_repo"
    return repo_url.replace("https://github.com/", "").replace("/", "_")


def build_pr_diff(files_changed: list) -> str:
    """Join per-file patches into one diff string for the agent prompts."""
    overview = ""
    for file_data in files_changed:
        overview += f"\n--- {file_data['filename']} ---\n{file_data.get('patch') or 'No diff extracted'}\n"
    return overview
