"""Keep secrets out of dashboard responses."""

import re
from urllib.parse import urlsplit


def public_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return bool(
            parsed.scheme in ("http", "https")
            and parsed.hostname
            and parsed.username is None
            and not parsed.query
            and not parsed.fragment
            and "\\" not in value
        )
    except ValueError:
        return False


def public_config(value):
    """Filter legacy nested configs as well as new models."""
    if isinstance(value, list):
        return [public_config(item) for item in value]
    if isinstance(value, str) and "://" in value and not public_url(value):
        return None
    if not isinstance(value, dict):
        return value

    def safe(key, item):
        name = re.sub(r"[-_. ]", "", key.lower())
        if name != "modelkey" and name.endswith(
            ("key", "token", "secret", "password", "passwd", "authorization", "headers", "credentials", "cookie")
        ):
            return False
        return not isinstance(item, str) or "://" not in item or public_url(item)

    return {key: public_config(item) for key, item in value.items() if safe(key, item)}
