import httpx


def split_url_auth(url: str) -> tuple[httpx.URL, httpx.BasicAuth | None]:
    """Keep Basic Auth credentials out of HTTP request URLs and logs."""
    endpoint = httpx.URL(url)
    if not endpoint.userinfo:
        return endpoint, None
    auth = httpx.BasicAuth(endpoint.username, endpoint.password)
    return endpoint.copy_with(username=None, password=None), auth
