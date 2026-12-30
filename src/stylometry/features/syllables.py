"""Heuristic English syllable counting."""

import re
from functools import lru_cache

_VOWEL_GROUP = re.compile(r"[aeiouy]+")


@lru_cache(maxsize=50_000)
def count_syllables(word: str) -> int:
    """Estimate the syllables of an English word (always at least 1).

    Counts vowel groups, then corrects for the silent endings ``-e``, ``-es``
    and ``-ed``. An approximation: expect an error on irregular words.
    """
    letters = re.sub(r"[^a-z]", "", word.lower())
    count = len(_VOWEL_GROUP.findall(letters))
    silent_e = letters.endswith("e") and not re.search(r"([^aeiouy]l|[aeiouy])e$", letters)
    silent_ed = re.search(r"[^aeiouytd]ed$", letters)
    silent_es = re.search(r"[^aeiouyscxzgh]es$", letters) and not re.search(
        r"[^aeiouy]les$", letters
    )
    if silent_e or silent_ed or silent_es:
        count -= 1
    return max(count, 1)
