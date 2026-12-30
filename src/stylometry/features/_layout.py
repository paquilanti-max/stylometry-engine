"""Line patterns shared by the extractors that look at layout."""

import re

BULLET = re.compile(r"^[ \t]*[-*+•‣◦▪–][ \t]+\S", re.MULTILINE)
NUMBERED = re.compile(r"^[ \t]*\(?(?:\d{1,3}|[a-zA-Z])[.)][ \t]+\S", re.MULTILINE)
HEADER = re.compile(r"^(?:#{1,6}[ \t]+\S.*|\*\*[^*\n]+\*\*:?[ \t]*)$", re.MULTILINE)


def numbered_lines(text: str) -> int:
    """Count numbered lines; a lone one (``J. Smith said``) is not a list."""
    lines = [match.group() for match in NUMBERED.finditer(text)]
    return len(lines) if len(lines) >= 2 else 0


def bullet_lines(text: str) -> int:
    """Count bulleted lines; a lone one may be a line of dialogue after a dash."""
    count = len(BULLET.findall(text))
    return count if count >= 2 else 0
