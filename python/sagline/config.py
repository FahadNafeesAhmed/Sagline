"""Read Sagline .cfg files (the same files the C++ core reads).

Format: one `key = value` per line, `#` starts a comment. Values are numbers,
true/false, or bare strings. Keeping the format this plain means the onboard
C++ program needs no JSON library.
"""

from __future__ import annotations

from pathlib import Path


def _parse_value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg: dict = {}
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected 'key = value'")
        key, value = (part.strip() for part in line.split("=", 1))
        cfg[key] = _parse_value(value)
    if overrides:
        cfg.update(overrides)
    return cfg
