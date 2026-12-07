import json
import os
import re
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-Unix fallback
    fcntl = None


SECRET_ENV_NAMES = {
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "SILICONFLOW_API_KEY",
}

SECRET_KEY_MARKERS = (
    "api_key",
    "apikey",
    "authorization",
    "access_token",
    "refresh_token",
    "secret",
)

TOKEN_PATTERNS = (
    (re.compile(r"sk-[A-Za-z0-9._-]{12,}"), "sk-[REDACTED]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._-]+", re.IGNORECASE), "Bearer [REDACTED]"),
)


def _secret_values(extra_secrets=None):
    values = []
    for name in SECRET_ENV_NAMES:
        value = os.environ.get(name)
        if value and len(value.strip()) >= 4:
            values.append(value.strip())
    for value in extra_secrets or []:
        if isinstance(value, str) and len(value.strip()) >= 4:
            values.append(value.strip())
    return values


def redact_text(value, extra_secrets=None):
    if not isinstance(value, str):
        return value

    redacted = value
    for secret in _secret_values(extra_secrets):
        redacted = redacted.replace(secret, "[REDACTED]")
    for pattern, replacement in TOKEN_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def redact_value(value, extra_secrets=None):
    if isinstance(value, str):
        return redact_text(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        return [redact_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            key_text = str(key)
            key_norm = key_text.lower().replace("-", "_")
            if any(marker in key_norm for marker in SECRET_KEY_MARKERS):
                redacted[key_text] = "[REDACTED]"
            else:
                redacted[key_text] = redact_value(item, extra_secrets=extra_secrets)
        return redacted
    return value


def write_llm_io_record(path, record, enabled, extra_secrets=None):
    if not enabled or not path:
        return

    output_path = Path(path)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        safe_record = redact_value(record, extra_secrets=extra_secrets)
        line = json.dumps(safe_record, default=str, sort_keys=True)
        with output_path.open("a", encoding="utf-8") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(line + "\n")
            handle.flush()
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        print(f"Warning: failed to write LLM I/O log {output_path}: {type(exc).__name__}: {exc}")
