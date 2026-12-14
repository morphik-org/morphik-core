"""Keep secrets out of dashboard responses. Resolve saved choices only within the caller's scope."""

import re
from urllib.parse import urlsplit

from fastapi import HTTPException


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


# A saved provider key must never be combined with a request-supplied destination,
# headers, callback or provider override. Only permit the corresponding model family.
_MODEL_PREFIXES = {
    "openai": ("gpt-", "o1", "o3", "o4", "openai/"),
    "anthropic": ("claude-", "anthropic/"),
    "google": ("gemini/",),
    "groq": ("groq/",),
    "deepseek": ("deepseek/",),
    "together": ("together_ai/",),
    "azure": ("azure/",),
}


def resolve_selection(selection, records):
    """Resolve only records already scoped to (user_id, app_id). Never mutate the request."""
    if "saved_model_id" in selection:
        if set(selection) != {"saved_model_id"} or not isinstance(selection["saved_model_id"], str):
            raise HTTPException(400, "Invalid saved model selection")
        entry = next(
            (
                model
                for record in records
                if record.provider == "custom"
                for model in record.config_data.get("models", [])
                if model.get("id") == selection["saved_model_id"]
            ),
            None,
        )
        if entry is None:
            raise HTTPException(404, "Saved model not found")
        provider = entry["provider"]
        config = dict(entry["config"])
        # Older models can carry their own credential. Never merge any
        # request fields or a different provider's key into those settings.
        if provider not in _MODEL_PREFIXES or config.get("api_key"):
            return config
    else:
        if set(selection) != {"model", "saved_provider"}:
            raise HTTPException(400, "Invalid saved provider selection")
        provider = selection["saved_provider"]
        config = {"model": selection["model"]}

    model = config.get("model") or config.get("model_name")
    if (
        not isinstance(provider, str)
        or not isinstance(model, str)
        or not model.startswith(_MODEL_PREFIXES.get(provider, ()))
        or not re.fullmatch(r"[a-zA-Z0-9_./:-]+", model)
        or ".." in model
        or "://" in model
    ):
        raise HTTPException(400, "Invalid provider model")

    settings = next((row.config_data for row in records if row.provider == provider), None)
    if not settings or not settings.get("apiKey"):
        raise HTTPException(400, "Configure a provider key first")
    allowed = {"model", "model_name", "temperature", "max_tokens", "top_p", "vision", "api_version"}
    if config.keys() - allowed:
        raise HTTPException(400, "Set the destination in provider settings")
    base_url = settings.get("baseUrl")
    if base_url:
        if not public_url(base_url):
            raise HTTPException(400, "Invalid saved provider URL")
        config["api_base"] = base_url
    return {**config, "api_key": settings["apiKey"]}
