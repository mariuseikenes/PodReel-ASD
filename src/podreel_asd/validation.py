import re

CLIP_ID_REGEX = r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,127}$"
CLIP_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_][A-Za-z0-9_-]{0,127}\Z")


def validate_clip_id(clip_id: str) -> str:
    """Validate that clip_id is a safe identifier (1-128 chars, [A-Za-z0-9_-], no leading hyphen)."""
    if not isinstance(clip_id, str) or not CLIP_ID_PATTERN.fullmatch(clip_id):
        raise ValueError(
            "Invalid clip_id: must be 1-128 characters of [A-Za-z0-9_-] and must not start with '-'"
        )
    return clip_id
