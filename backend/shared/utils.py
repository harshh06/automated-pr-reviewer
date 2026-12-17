def get_namespace(repo_url: str) -> str:
    # "https://github.com/user/repo" → "user_repo"
    return repo_url.replace("https://github.com/", "").replace("/", "_")
